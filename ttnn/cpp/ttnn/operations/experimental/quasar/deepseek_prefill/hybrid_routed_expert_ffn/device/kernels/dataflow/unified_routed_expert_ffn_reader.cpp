// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader kernel for unified_routed_expert_ffn.
//
// Per-core responsibilities, sequenced over `effective_chunks` chunks
// (effective_chunks = ceil(this expert's token count / chunk_M_tiles)):
//   - Read counts/idx_table scratch once at kernel start to discover this
//     expert's active token count. x is the shared dispatched buffer and this
//     expert's rows begin at start[global_id] (fusing what
//     deepseek_prefill::extract did); the reader adds (start / TILE) *
//     K_gate_tiles to every x page index.
//   - Phase 1 (gate matmul, fused with phase 2): per K-block, sender at
//     gx=0 NoC-mcasts the x K-block to its M-row receivers (in0 mcast);
//     sender at gy=0 NoC-mcasts the gate+up K-block to its N-col
//     receivers (in1 mcast). Handshakes are per-K-block ready/valid
//     sems (in0_*_sem, in1_*_sem).
//   - Phase 4 (down matmul): per K-block kb, exactly one core in the
//     M-row (gx==kb) is the "activated sender" — it L1-mcasts its
//     cb_activated tiles to all M-row cores' cb_in0_down_full (with
//     loopback) using act_{ready,valid}_sem. The in1_down sender at
//     gy=0 mcasts the down K-block weight in parallel on the other NoC.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/debug/assert.h"
#include "experimental/kernel_args.h"
#include "../adaptive_chunk.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/unified_routed_expert_ffn/device/kernels/weight_runs.hpp"

// Under HYB_NS this body is one pass of the hybrid op's merged kernel
// (hybrid_routed_expert_ffn/device/kernels/hybrid_*.cpp); the namespace keeps the two passes apart.
#ifdef HYB_NS
namespace HYB_NS {
#endif

void kernel_main() {
    // -------------------------- runtime args ------------------------------
    const uint32_t my_mt = get_arg(args::my_mt);
    const uint32_t my_nt_gu = get_arg(args::my_nt_gu);
    const uint32_t my_nt_d = get_arg(args::my_nt_d);

    // Weight-multicast runtime args.
    const uint32_t is_in1_sender_u32 = get_arg(args::is_in1_sender);
    const bool is_in1_sender = is_in1_sender_u32 != 0;
    const uint32_t in1_num_receivers = get_arg(args::in1_num_receivers);
    const uint32_t in1_mcast_nx_start = get_arg(args::in1_mcast_nx_start);
    const uint32_t in1_mcast_ny_start = get_arg(args::in1_mcast_ny_start);
    const uint32_t in1_mcast_nx_end = get_arg(args::in1_mcast_nx_end);
    const uint32_t in1_mcast_ny_end = get_arg(args::in1_mcast_ny_end);
    const uint32_t in1_sender_nx = get_arg(args::in1_sender_nx);
    const uint32_t in1_sender_ny = get_arg(args::in1_sender_ny);

    // x (in0) multicast runtime args.
    const uint32_t is_in0_sender_u32 = get_arg(args::is_in0_sender);
    const bool is_in0_sender = is_in0_sender_u32 != 0;
    const uint32_t in0_num_receivers = get_arg(args::in0_num_receivers);
    const uint32_t in0_mcast_nx_start = get_arg(args::in0_mcast_nx_start);
    const uint32_t in0_mcast_ny_start = get_arg(args::in0_mcast_ny_start);
    const uint32_t in0_mcast_nx_end = get_arg(args::in0_mcast_nx_end);
    const uint32_t in0_mcast_ny_end = get_arg(args::in0_mcast_ny_end);
    const uint32_t in0_sender_nx = get_arg(args::in0_sender_nx);
    const uint32_t in0_sender_ny = get_arg(args::in0_sender_ny);

    // UP_SPLIT local handshake (reader <-> writer): up_go = slot reserved,
    // up_done = up block landed in L1. Monotonic; gy=0 in1-sender cores only.
    Semaphore<> up_go_sem(sem::up_go);
    Semaphore<> up_done_sem(sem::up_done);

    // M-row NoC coord table: GRID_X (x, y) pairs. Used to resolve the sender's NoC
    // addr per phase-4 K-block kb (= gx).
    const auto m_row_noc = get_arg(args::m_row_noc);

    // -------------------------- compile-time args -------------------------
    constexpr uint32_t experts_per_chip = get_arg(args::experts_per_chip);
    // per_core_M_max: the CB-sized maximum per-core M (= chunk_M_max / GRID_Y).
    // The RUNTIME per_core_M is picked from each expert's device token count below
    // and is <= this. CBs are allocated to the max; a smaller runtime pick uses fewer.
    constexpr uint32_t per_core_M_max = get_arg(args::per_core_M_max);
    constexpr uint32_t per_core_N_gu = get_arg(args::per_core_N_gu);
    constexpr uint32_t per_core_N_d = get_arg(args::per_core_N_d);
    constexpr uint32_t K_gate_tiles = get_arg(args::K_gate_tiles);
    constexpr uint32_t K_down_tiles = get_arg(args::K_down_tiles);
    constexpr uint32_t in0_block_w_gu = get_arg(args::in0_block_w_gu);
    constexpr uint32_t in0_block_w_d = get_arg(args::in0_block_w_d);
    constexpr uint32_t N_gate_tiles_full = get_arg(args::N_gate_tiles_full);
    constexpr uint32_t N_down_tiles_full = get_arg(args::N_down_tiles_full);
    constexpr uint32_t M_tiles_full = get_arg(args::M_tiles_full);
    // num_chunks_max: compile-time upper bound on the runtime chunk count (clamp).
    // chunk_M_max: CB-sized maximum chunk (per_core_M_max * GRID_Y); the runtime
    // picker never exceeds it.
    constexpr uint32_t num_chunks_max = get_arg(args::num_chunks_max);
    constexpr uint32_t chunk_M_max = get_arg(args::chunk_M_max);
    constexpr uint32_t GRID_X_NOC = get_arg(args::GRID_X_NOC);  // M-row mcast group size
    constexpr uint32_t K_down_tiles_padded = get_arg(args::K_down_tiles_padded);
    // `up` read mode: reader_reads_up = reader does the DRAM read (LEGACY);
    // reader_mcasts_up = reader NoC-0 mcasts up (UP_SPLIT: writer reads it on
    // NoC 1 into cb_in1_up); both 0 = UP_WRITER_MCAST, reader skips up.
    constexpr uint32_t reader_reads_up = get_arg(args::reader_reads_up);
    constexpr uint32_t reader_mcasts_up = get_arg(args::reader_mcasts_up);
    // x_is_row_major: x is ROW_MAJOR bf16 — stream sticks into cb_x_rm for the
    // compute kernel to tilize. 0 => x is TILE bf8_b, read directly.
    constexpr uint32_t x_is_row_major = get_arg(args::x_is_row_major);
#ifdef X_IS_ROW_MAJOR
    constexpr uint32_t cb_x_rm = dfb::x_rm;
#else
    constexpr uint32_t cb_x_rm = 0;  // not bound when x is TILE; never touched
#endif
    // Tile height: rows (token-row sticks) per tile-row. Used to size row-major
    // reads and to convert token counts to tile-rows.
    constexpr uint32_t TILE_HEIGHT = get_arg(args::TILE_HEIGHT);
    // Byte size of one row-major x element: x is bf16 in the row-major path.
    constexpr uint32_t X_RM_ELEM_BYTES = get_arg(args::X_RM_ELEM_BYTES);
    // UP_SPLIT iff the reader multicasts up but does not read it from DRAM.
    constexpr bool up_split = (reader_mcasts_up != 0) && (reader_reads_up == 0);

    constexpr uint32_t g_in1_block_num_tiles = per_core_N_gu * in0_block_w_gu;
    // CB block sizes are the compile-time MAX and never vary with the runtime
    // per_core_M. Only the DRAM reads and the multicast payload below shrink to
    // the live rows (#50885); the CB pointers always advance by a full max block.
    // A block size that changed between experts would overshoot fifo_limit, which
    // only wraps on exact equality — see the note in adaptive_chunk.hpp.
    constexpr uint32_t g_in0_block_tiles_max = per_core_M_max * in0_block_w_gu;
    constexpr uint32_t act_tiles_max = per_core_M_max * in0_block_w_d;
    // cb_in0_down_full stays sized to the compile-time MAX per-core M: the down
    // matmul keeps a full ring and MAC-skips rows >= the runtime per_core_M, so
    // the reader pushes the full block (filling only per_core_M runtime rows via
    // the activated mcast; the rest are MAC-skipped downstream).
    constexpr uint32_t d_in0_block_num_tiles = per_core_M_max * in0_block_w_d;
    constexpr uint32_t d_in1_block_num_tiles = per_core_N_d * in0_block_w_d;
    constexpr uint32_t num_blocks_gu = K_gate_tiles / in0_block_w_gu;
    constexpr uint32_t num_blocks_d = K_down_tiles_padded / in0_block_w_d;

    // DOWN_SPLIT: K-rows of each down block this RISC reads on NoC 0; the writer reads
    // [down_split_k, in0_block_w_d) on NoC 1. Equals in0_block_w_d when the split is off.
    constexpr uint32_t down_split_k = get_arg(args::down_split_k);
    constexpr bool split_down = down_split_k < in0_block_w_d;
    // IN1_WRITER_MCAST: 1 => the WRITER runs the gate/up multicast on its own NoC 1
    // and this RISC only reads gate from DRAM, so the read overlaps the multicast.
    constexpr bool writer_mcasts_in1 = get_arg(args::writer_mcasts_in1) != 0;
    constexpr uint32_t min_active_tokens = get_arg(args::min_active_tokens);
    constexpr uint32_t max_active_tokens = get_arg(args::max_active_tokens);
    // Tile columns per DRAM ND shard of the weight tensors, 0 when they are DRAM-interleaved.
    // A core's per_core_N-wide slice of one K-row is exactly one shard, so it reads as a single
    // NoC transaction instead of per_core_N of them; see weight_runs.hpp. gate and up share one
    // value (the program factory pins them equal), down carries its own.
    constexpr uint32_t GU_SHARD_W = get_arg(args::GU_SHARD_W);
    constexpr uint32_t D_SHARD_W = get_arg(args::D_SHARD_W);
    using GuRuns = unified_routed_expert_ffn::WeightRuns<GU_SHARD_W>;
    using DRuns = unified_routed_expert_ffn::WeightRuns<D_SHARD_W>;

    const auto x_acc = TensorAccessor(tensor::x);
    // Row-major x accessor (x_is_row_major): x is a ROW_MAJOR bf16 buffer whose
    // page is one token-row stick = emb elements = K_gate_tiles*TILE_HEIGHT bf16
    // (X_RM_ELEM_BYTES each). Partial-stick reads index page_id=token-row,
    // offset_bytes=column window. Only used in the row-major path; the tile-page
    // x_acc above serves the TILE path.
    const auto x_acc_rm = TensorAccessor(tensor::x);

    // Per-expert gate/up/down weights: one binding per local expert in each sequence. Every expert
    // has expert 0's layout (the device operation checks it), so the per-expert accessor is built
    // inside the expert loop from that layout and the expert's binding address.
    const auto binding_addresses = [](const auto& sequence) {
        return std::apply(
            [](auto... binding) {
                return std::array<uint32_t, sizeof...(binding)>{
                    get_common_arg_val<uint32_t>(decltype(binding)::addr_crta_offset / sizeof(uint32_t))...};
            },
            sequence);
    };
    constexpr auto gate_args = std::tuple_element_t<0, std::remove_cv_t<decltype(tensor::gate_projs)>>::args;
    constexpr auto up_args = std::tuple_element_t<0, std::remove_cv_t<decltype(tensor::up_projs)>>::args;
    constexpr auto down_args = std::tuple_element_t<0, std::remove_cv_t<decltype(tensor::down_projs)>>::args;
    const auto gate_addrs = binding_addresses(tensor::gate_projs);
    const auto up_addrs = binding_addresses(tensor::up_projs);
    const auto down_addrs = binding_addresses(tensor::down_projs);

    const auto counts_acc = TensorAccessor(tensor::counts);
    const auto idx_acc = TensorAccessor(tensor::idx_table);

    // `start` (= expert_region_offsets) accessor. Its buffer binding is shared
    // across all worker cores.
    const auto start_acc = TensorAccessor(tensor::start);

#ifdef FUSE_BIAS
    // gpt-oss expert biases, one binding per local expert in each sequence. Read per
    // expert in the loop, added by the compute kernel (gate/up before the activation,
    // down after the down matmul).
    constexpr auto gate_bias_args = std::tuple_element_t<0, std::remove_cv_t<decltype(tensor::gate_biases)>>::args;
    constexpr auto up_bias_args = std::tuple_element_t<0, std::remove_cv_t<decltype(tensor::up_biases)>>::args;
    constexpr auto down_bias_args = std::tuple_element_t<0, std::remove_cv_t<decltype(tensor::down_biases)>>::args;
    const auto gate_bias_addrs = binding_addresses(tensor::gate_biases);
    const auto up_bias_addrs = binding_addresses(tensor::up_biases);
    const auto down_bias_addrs = binding_addresses(tensor::down_biases);
    DataflowBuffer cb_gate_bias_obj(dfb::gate_bias);
    DataflowBuffer cb_up_bias_obj(dfb::up_bias);
    DataflowBuffer cb_down_bias_obj(dfb::down_bias);
#endif

    // D2.0 NoC handles. `noc` uses default noc_index for mcasts/sem ops.
    // `noc_read` forces NoC 0 for DRAM weight/page reads — the kernel issues
    // those concurrently with mcast traffic on the kernel's default NoC for
    // dual-NoC parallelism (see in1_down + activated mcast in phase 4).
    Noc noc;
    Noc noc_read(0);

    // D2.0 DataflowBuffer wrappers for method-form access.
    DataflowBuffer cb_in0_x_obj(dfb::in0_x);
    DataflowBuffer cb_in1_gate_obj(dfb::in1_gate);
    DataflowBuffer cb_in1_up_obj(dfb::in1_up);
    DataflowBuffer cb_in1_down_obj(dfb::in1_down);
    DataflowBuffer cb_in0_down_full_obj(dfb::in0_down_full);
    DataflowBuffer cb_counts_scratch_obj(dfb::counts_scratch);
    DataflowBuffer cb_idx_scratch_obj(dfb::idx_scratch);
    // cb_start_scratch holds the fetched `start` page.
    DataflowBuffer cb_start_scratch_obj(dfb::start_scratch);
    DataflowBuffer cb_x_rm_obj(cb_x_rm);
    DataflowBuffer cb_activated_obj(dfb::activated);

    // x CB for the in0 path: the reader is its only producer in both layouts.
    // TILE: a fixed per-row sender reads cb_in0_x tiles from DRAM and multicasts them.
    // Row-major x is tilized ONCE per M-row (tilize_once): gate/up K-block kb has one
    // owner core per M-row (adaptive_chunk::x_owner_col). The owner reads the block's bf16 sticks
    // into its own cb_x_rm (one block AHEAD, so its compute can tilize kb+1 while the
    // row MACs kb), its compute tilizes them into cb_x_tilized (bf8_b), and this
    // reader multicasts cb_x_tilized into every row core's cb_in0_x, itself included.
    // That halves the multicast bytes (bf8_b vs bf16) and leaves the 10 non-owners
    // with no tilize at all. The TILE path keeps the fixed x sender below.
    constexpr bool tilize_once = x_is_row_major != 0;
#ifdef X_IS_ROW_MAJOR
    constexpr uint32_t cb_x_tilized = dfb::x_tilized;
#else
    constexpr uint32_t cb_x_tilized = 0;  // not bound when x is TILE; never touched
#endif
    DataflowBuffer cb_x_tilized_obj(cb_x_tilized);
    DataflowBuffer x_stage_obj(dfb::in0_x);

    // D2.0 Semaphore wrappers.
    Semaphore<> in1_ready_sem(sem::in1_ready);
    Semaphore<> in1_valid_sem(sem::in1_valid);
    Semaphore<> in0_ready_sem(sem::in0_ready);
    Semaphore<> in0_valid_sem(sem::in0_valid);
    // Activated L1 mcast sems. Sender (gx == kb at phase-4 K-block kb) waits
    // on its act_ready_sem for GRID_X - 1 incs from the receivers; then
    // mcasts cb_activated -> all M-row cores' cb_in0_down_full L1; then
    // mcasts act_valid_sem to release receivers.
    Semaphore<> act_ready_sem(sem::act_ready);
    Semaphore<> act_valid_sem(sem::act_valid);

    // Look up active token count for this expert from device-side buffers.
    // Reserve+read+push so the compute kernel (TRISC) and writer kernel
    // (BRISC) can cb_wait_front on these CBs and read the same L1 data.
    //
    // Each scratch CB is a single page sized (host-side) to hold up to
    // MAX_GLOBAL_EXPERTS UINT32 entries, so `1` here is the whole buffer and a
    // single async_read lands the entire counts / idx vector. The
    // later counts_ptr[global_expert_id] / idx_ptr[local_expert_id] indexing
    // therefore stays in-bounds for any model up to MAX_GLOBAL_EXPERTS experts
    // (DeepSeek V3 256, Kimi 384, ... up to 1024).
    cb_counts_scratch_obj.reserve_back(1);
    cb_idx_scratch_obj.reserve_back(1);
    const uint32_t counts_l1 = cb_counts_scratch_obj.get_write_ptr();
    const uint32_t idx_l1 = cb_idx_scratch_obj.get_write_ptr();
    const uint32_t counts_page_size = counts_acc.get_aligned_page_size();
    const uint32_t idx_page_size = idx_acc.get_aligned_page_size();
    // The `start` page rides the counts broadcast too: it lands in cb_start_scratch at the
    // same L1 address on every core, so no core issues its own start read.
    const uint32_t start_l1 = cb_start_scratch_obj.get_write_ptr();
    const uint32_t start_page_size = start_acc.get_aligned_page_size();
    {
        // COUNTS_BCAST: one core reads the two pages and multicasts them to the grid.
        // Every core needs counts/idx to derive its chunking, but all of them hitting the
        // same two DRAM pages at once serialises on a single bank. One read plus one L1
        // multicast pays the DRAM latency once.
        const bool is_counts_reader = get_arg(args::is_counts_reader) != 0;
        const uint32_t cb_nx_start = get_arg(args::cb_nx_start);
        const uint32_t cb_ny_start = get_arg(args::cb_ny_start);
        const uint32_t cb_nx_end = get_arg(args::cb_nx_end);
        const uint32_t cb_ny_end = get_arg(args::cb_ny_end);
        Semaphore<> counts_valid_sem(sem::counts_valid);
        const uint32_t counts_num_receivers = get_arg(args::counts_num_receivers);
        if (is_counts_reader) {
            noc_read.async_read(counts_acc, CoreLocalMem<uint32_t>(counts_l1), counts_page_size, {.page_id = 0}, {});
            noc_read.async_read(idx_acc, CoreLocalMem<uint32_t>(idx_l1), idx_page_size, {.page_id = 0}, {});
            noc_read.async_read(start_acc, CoreLocalMem<uint32_t>(start_l1), start_page_size, {.page_id = 0}, {});
            noc_read.async_read_barrier();
            if (counts_num_receivers > 0) {
                // linked=true so the valid-sem multicast is ordered behind all three data
                // multicasts on the same reserved path (as for the weight mcast).
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(counts_l1),
                    cb_counts_scratch_obj,
                    counts_page_size,
                    counts_num_receivers,
                    {.offset_bytes = 0},
                    {.noc_x_start = cb_nx_start,
                     .noc_y_start = cb_ny_start,
                     .noc_x_end = cb_nx_end,
                     .noc_y_end = cb_ny_end},
                    /*linked=*/true);
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(idx_l1),
                    cb_idx_scratch_obj,
                    idx_page_size,
                    counts_num_receivers,
                    {.offset_bytes = 0},
                    {.noc_x_start = cb_nx_start,
                     .noc_y_start = cb_ny_start,
                     .noc_x_end = cb_nx_end,
                     .noc_y_end = cb_ny_end},
                    /*linked=*/true);
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(start_l1),
                    cb_start_scratch_obj,
                    start_page_size,
                    counts_num_receivers,
                    {.offset_bytes = 0},
                    {.noc_x_start = cb_nx_start,
                     .noc_y_start = cb_ny_start,
                     .noc_x_end = cb_nx_end,
                     .noc_y_end = cb_ny_end},
                    /*linked=*/true);
                noc.async_writes_flushed();
                counts_valid_sem.set(1);
                counts_valid_sem.set_multicast<NocOptions::DEFAULT>(
                    noc, cb_nx_start, cb_ny_start, cb_nx_end, cb_ny_end, counts_num_receivers);
            }
        } else {
            counts_valid_sem.wait(1);
            // Reset our own copy rather than trusting the runtime to re-init semaphores on
            // every launch: each core waits on its OWN L1 copy, so a cached program must
            // not see a stale 1 and skip the wait — that would read the previous
            // invocation's counts, silently correct only while consecutive calls agree.
            counts_valid_sem.set(0);
        }
    }
    cb_counts_scratch_obj.push_back(1);
    cb_idx_scratch_obj.push_back(1);

    const volatile tt_l1_ptr uint32_t* counts_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_l1);
    const volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);

    // The `start` (= expert_region_offsets) page arrived with the counts broadcast
    // above and stays resident. x is the shared dispatched buffer; each expert's rows
    // begin at start[global_id]. Indexed per expert in the loop below (must agree
    // with the writer's row_offset_tiles so x is read and y is written to the same
    // region).
    cb_start_scratch_obj.reserve_back(1);
    cb_start_scratch_obj.push_back(1);
    const volatile tt_l1_ptr uint32_t* start_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(start_l1);

    const uint32_t x_tile_bytes = cb_in0_x_obj.get_tile_size();
    const uint32_t gate_tile_bytes = cb_in1_gate_obj.get_tile_size();
    const uint32_t up_tile_bytes = cb_in1_up_obj.get_tile_size();
    const uint32_t down_tile_bytes = cb_in1_down_obj.get_tile_size();

    // Weight-multicast handshake constants (see the K-block loops below).
    constexpr uint32_t IN1_VALID = 1;
    constexpr uint32_t IN0_VALID = 1;

    // UP_SPLIT handshake counter, kept in lockstep with the writer's ACROSS all
    // experts: both kernels loop experts in the same order with the same
    // per-expert effective_chunks, so the per-K-block increments stay matched.
    uint32_t up_seq = 0;
    // Separate counter and sems so the gate/up slot indexing stays a pure gate/up count.
    uint32_t down_seq = 0;
    Semaphore<> down_go_sem(sem::down_go);
    Semaphore<> down_done_sem(sem::down_done);
    // IN1_WRITER_MCAST handshake: gate/up blocks only, so it needs its own counter
    // for the same cross-chunk reason down_seq does.
    Semaphore<> mcast_go_sem(sem::mcast_go);
    Semaphore<> mcast_done_sem(sem::mcast_done);
    uint32_t mc_seq = 0;

    // ======================= per-local-expert loop =======================
    // Per expert we resolve its global id (idx_table[e]), token count
    // (counts[global_id]), region offset (start[global_id]) and per-expert
    // weight accessors, then drive the same chunked matmul pipeline.
    for (uint32_t local_expert_id = 0; local_expert_id < experts_per_chip; ++local_expert_id) {
        const auto gate_acc = TensorAccessor(gate_args, gate_addrs[local_expert_id], gate_tile_bytes);
        const auto up_acc = TensorAccessor(up_args, up_addrs[local_expert_id], up_tile_bytes);
        const auto down_acc = TensorAccessor(down_args, down_addrs[local_expert_id], down_tile_bytes);

        const uint32_t global_expert_id = idx_ptr[local_expert_id];
        // Hybrid dispatch: experts outside this op's band belong to the other routed-expert
        // op and are dropped here exactly like a zero count.
        const uint32_t count_value =
            adaptive_chunk::count_in_band(counts_ptr[global_expert_id], min_active_tokens, max_active_tokens);
        // counts[] is device-produced and unvalidated: bound it by the capacity
        // this program was built for (num_chunks_max * chunk_M_max tile-rows)
        // BEFORE deriving anything from it. The clamp is arithmetic so it also
        // holds in Release, where ASSERT is a no-op; the assert below still
        // hard-fails a mismatch in watcher builds. Compute and writer clamp
        // identically, so all three keep the same row mapping (see
        // adaptive_chunk::clamp_count_tiles).
        const uint32_t count_tiles_raw = (count_value + TILE_HEIGHT - 1) / TILE_HEIGHT;
        const uint32_t count_tiles =
            adaptive_chunk::clamp_count_tiles(count_tiles_raw, chunk_M_max, num_chunks_max, M_tiles_full);
        ASSERT(count_tiles == count_tiles_raw);
        // Runtime chunk layout from THIS expert's actual token count (identical
        // math in the compute and writer kernels, so all three agree on the row
        // mapping). Full chunks span chunk_M_max tile-rows; the tail chunk shrinks
        // per_core_M to the remainder, so per_core_M is per-chunk (see the chunk
        // loop) and adapts to each expert's own load with minimal phantom work.
        const uint32_t effective_chunks = adaptive_chunk::num_chunks(count_tiles, chunk_M_max);

        // x-read row offset: this expert's rows begin at start[global_id].
        // Convert the token row to a tile-page offset (row_tile * K_gate_tiles)
        // for the TILE path; the row-major path offsets the token-row stick.
        const uint32_t start_value = start_ptr[global_expert_id];
        const uint32_t x_start_tile_idx = (start_value / TILE_HEIGHT) * K_gate_tiles;
        const uint32_t x_start_stick = start_value;

        // Pre-zero bound: rows past min(count_tiles, M_tiles_full) are invalid
        // and must feed zeros to the matmul (see the per-chunk pre-zero below).
        const uint32_t M_bound = (count_tiles < M_tiles_full) ? count_tiles : M_tiles_full;

#ifdef FUSE_BIAS
        // This expert's N-column slice of its (1, N) biases. The compute
        // kernel wait_fronts then pops at the end of this expert so the next
        // expert can reuse the single-buffered bias CBs. Bias is a single
        // tile-row tensor, so the DRAM page index == tile column. Phantom
        // columns (col >= actual N) are zero-filled: unlike the per-K-block
        // weight reads this runs once per expert, so the fill is cheap, and it
        // keeps the bias add from turning a phantom column into Inf/NaN. Those
        // columns are discarded either way — the gate/up ones by the down
        // phase's K bound, the down ones by the writer.
        {
            const uint32_t gbias_tb = cb_gate_bias_obj.get_tile_size();
            const auto gate_bias_acc = TensorAccessor(gate_bias_args, gate_bias_addrs[local_expert_id], gbias_tb);
            const auto up_bias_acc =
                TensorAccessor(up_bias_args, up_bias_addrs[local_expert_id], cb_up_bias_obj.get_tile_size());
            const auto down_bias_acc =
                TensorAccessor(down_bias_args, down_bias_addrs[local_expert_id], cb_down_bias_obj.get_tile_size());
            cb_gate_bias_obj.reserve_back(per_core_N_gu);
            cb_up_bias_obj.reserve_back(per_core_N_gu);
            uint32_t lg = cb_gate_bias_obj.get_write_ptr();
            uint32_t lu = cb_up_bias_obj.get_write_ptr();
            for (uint32_t n = 0; n < per_core_N_gu; ++n) {
                const uint32_t col = my_nt_gu * per_core_N_gu + n;
                if (col < N_gate_tiles_full) {
                    noc_read.async_read(gate_bias_acc, CoreLocalMem<uint32_t>(lg), gbias_tb, {.page_id = col}, {});
                    noc_read.async_read(up_bias_acc, CoreLocalMem<uint32_t>(lu), gbias_tb, {.page_id = col}, {});
                } else {
                    volatile tt_l1_ptr uint64_t* pg = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(lg);
                    volatile tt_l1_ptr uint64_t* pu = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(lu);
                    for (uint32_t i = 0; i < gbias_tb / 8; ++i) {
                        pg[i] = 0;
                        pu[i] = 0;
                    }
                }
                lg += gbias_tb;
                lu += gbias_tb;
            }
            const uint32_t dbias_tb = cb_down_bias_obj.get_tile_size();
            cb_down_bias_obj.reserve_back(per_core_N_d);
            uint32_t ld = cb_down_bias_obj.get_write_ptr();
            for (uint32_t n = 0; n < per_core_N_d; ++n) {
                const uint32_t col = my_nt_d * per_core_N_d + n;
                if (col < N_down_tiles_full) {
                    noc_read.async_read(down_bias_acc, CoreLocalMem<uint32_t>(ld), dbias_tb, {.page_id = col}, {});
                } else {
                    volatile tt_l1_ptr uint64_t* pd = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(ld);
                    for (uint32_t i = 0; i < dbias_tb / 8; ++i) {
                        pd[i] = 0;
                    }
                }
                ld += dbias_tb;
            }
            noc_read.async_read_barrier();
            cb_gate_bias_obj.push_back(per_core_N_gu);
            cb_up_bias_obj.push_back(per_core_N_gu);
            cb_down_bias_obj.push_back(per_core_N_d);
        }
#endif

        // Bound the chunk loop by effective_chunks (= ceil_div(count, chunk_M_tiles))
        // so this expert only does work proportional to its actual token count,
        // not the max-tokens-padded shape of the input. chunk_M_tiles / per_core_M
        // were picked from the count above; the row mapping is contiguous (core gy
        // owns rows [chunk*chunk_M + gy*per_core_M, + per_core_M)).
        for (uint32_t chunk = 0; chunk < effective_chunks; ++chunk) {
            // Per-chunk per_core_M: per_core_M_max for full chunks, a smaller divisor
            // for the tail. Chunk starts are UNIFORM at chunk*chunk_M_max (full chunks
            // are max_chunk; the tail is last, so its start is num_full*max_chunk too).
            const uint32_t per_core_M = adaptive_chunk::per_core_M_for_chunk(chunk, count_tiles, chunk_M_max);
            const uint32_t this_core_first_row = chunk * chunk_M_max + my_mt * per_core_M;

            // -------- PHASES 1+2 fused — push x ONCE per K-block, then gate then up.
            //
            // Per-K-block restructure for parallelism:
            //   Previously each K-block ran in0 mcast section FULLY then in1 mcast
            //   section FULLY in series on every core. That meant the kernel walked
            //   through every K-block as ~30µs(in0) + ~30µs(in1) = 60µs.
            //   Now we ack BOTH ready semaphores up-front (receivers signal both
            //   senders before either sender starts work), then both senders run
            //   their DRAM-read + NoC-mcast in parallel (in0 sender on M-row,
            //   in1 sender on N-col are disjoint sets of cores except (0,0)).
            //   Receivers wait for BOTH valid semaphores at the end. Halves the
            //   per-K-block elapsed time at small per_core_M where mcast/handshake
            //   overhead dominates compute.
            // Valid tile-rows of this core's M-row block; they form a contiguous prefix of
            // the block. Padding rows past the token count stay stale at the receivers and
            // are dropped downstream. A fully padding M-row multicasts no data, only the
            // valid sem, so receivers still advance.
            const uint32_t valid_tile_rows =
                (this_core_first_row < count_tiles)
                    ? ((count_tiles - this_core_first_row < per_core_M) ? (count_tiles - this_core_first_row)
                                                                        : per_core_M)
                    : 0;
            // tilize_once: read gate/up K-block b's bf16 sticks into this core's cb_x_rm for
            // its compute to tilize. Only rows < count_tiles are read, and within the last
            // one only the sticks < count_value; the rest is stale L1 in free-dim (token) rows,
            // dropped downstream, so there is no cross-row contamination.
            //
            // Issue and completion are split so the DRAM latency never blocks this RISC. The
            // compute tilizes block b ahead of its matmul of b-A (A = kXTilizeLookahead), so
            // b is barriered + pushed at the START of K-block b-A and issued at the END of
            // K-block b-A-2, a whole K-block earlier. A blocking read inside the K-block delayed
            // this core's acks and, on the weight-sender row, its gate read, which cost more
            // than the tilize it saved at small per_core_M.
            auto issue_x_rm_block = [&](uint32_t b) {
                constexpr uint32_t rm_kblock_bytes = in0_block_w_gu * TILE_HEIGHT * X_RM_ELEM_BYTES;
                const uint32_t col_off_bytes = b * rm_kblock_bytes;
                cb_x_rm_obj.reserve_back(g_in0_block_tiles_max);
                uint32_t l1_x = cb_x_rm_obj.get_write_ptr();
                for (uint32_t m = 0; m < valid_tile_rows; ++m) {
                    const uint32_t row_base = (this_core_first_row + m) * TILE_HEIGHT;
                    const uint32_t real_r =
                        (row_base + TILE_HEIGHT <= count_value) ? TILE_HEIGHT : (count_value - row_base);
                    for (uint32_t r = 0; r < real_r; ++r) {
                        noc_read.async_read(
                            x_acc_rm,
                            CoreLocalMem<uint32_t>(l1_x),
                            rm_kblock_bytes,
                            {.page_id = x_start_stick + row_base + r, .offset_bytes = col_off_bytes},
                            {});
                        l1_x += rm_kblock_bytes;
                    }
                    l1_x += (TILE_HEIGHT - real_r) * rm_kblock_bytes;
                }
            };
            auto finish_x_rm_block = [&]() {
                noc_read.async_read_barrier();
                cb_x_rm_obj.push_back(g_in0_block_tiles_max);
            };
            const uint32_t x_period = adaptive_chunk::x_owner_period(GRID_X_NOC, my_mt);
            const auto x_owner_of = [&](uint32_t b) {
                return adaptive_chunk::x_owner_col(b, GRID_X_NOC, my_mt, x_period);
            };
            const auto owns_x = [&](uint32_t b) { return b < num_blocks_gu && x_owner_of(b) == my_nt_gu; };
            constexpr uint32_t kAhead = adaptive_chunk::kXTilizeLookahead;
            if constexpr (tilize_once) {
                // Blocks below A have nothing to hide behind: their owners read them to
                // completion up front. Blocks A..A+1 have no K-block b-A-2 to be issued in.
                for (uint32_t b = 0; b < kAhead + 2; ++b) {
                    if (owns_x(b)) {
                        issue_x_rm_block(b);
                        if (b < kAhead) {
                            finish_x_rm_block();
                        }
                    }
                }
            }

            for (uint32_t kb = 0; kb < num_blocks_gu; ++kb) {
                // tilize_once ownership of this K-block.
                const uint32_t x_owner_gx = x_owner_of(kb);
                const bool is_x_owner = tilize_once && (my_nt_gu == x_owner_gx);
                if constexpr (tilize_once) {
                    if (owns_x(kb + kAhead)) {
                        finish_x_rm_block();
                    }
                }
                x_stage_obj.reserve_back(g_in0_block_tiles_max);
                cb_in1_gate_obj.reserve_back(g_in1_block_num_tiles);
                if constexpr (reader_mcasts_up) {
                    cb_in1_up_obj.reserve_back(g_in1_block_num_tiles);
                }

                // UP_SPLIT: slot reserved -> release writer to read `up` on NoC 1,
                // concurrent with the reader's NoC-0 `gate` read below.
                if constexpr (up_split) {
                    if (is_in1_sender) {
                        ++up_seq;
                        up_go_sem.set(up_seq);
                    }
                }

                // Step 1: receivers ack BOTH senders upfront so both senders can
                // proceed in parallel. The senders are usually disjoint sets of
                // cores; the only core that's both senders is (0,0) which doesn't
                // self-inc (it's its own sender for both).
                if constexpr (tilize_once) {
                    // The owner rotates per K-block, so its NoC address comes from the M-row
                    // table, as for the phase-4 activated sender.
                    if (!is_x_owner) {
                        in0_valid_sem.set(0);
                        const uint32_t owner_nx = m_row_noc[2 * x_owner_gx + 0];
                        const uint32_t owner_ny = m_row_noc[2 * x_owner_gx + 1];
                        in0_ready_sem.up(noc, owner_nx, owner_ny, 1);
                    }
                } else {
                    if (!is_in0_sender) {
                        in0_valid_sem.set(0);
                        in0_ready_sem.up(noc, in0_sender_nx, in0_sender_ny, 1);
                    }
                }
                if (!is_in1_sender) {
                    in1_valid_sem.set(0);
                    in1_ready_sem.up(noc, in1_sender_nx, in1_sender_ny, 1);
                }

                // Step 2: senders run their work. in0 sender path and in1 sender
                // path can each start as soon as their ready sem is satisfied —
                // for the common case where a core is one type of sender, the
                // work begins immediately. For core (0,0) (both senders), in0
                // runs first then in1, ~60µs sequentially — same as before.
                if (is_x_owner) {
                    // This core's compute tilized block kb into cb_x_tilized one block ago.
                    cb_x_tilized_obj.wait_front(g_in0_block_tiles_max);
                    in0_ready_sem.wait(GRID_X_NOC - 1);
                    in0_ready_sem.set(0);
                    const uint32_t src_l1 = cb_x_tilized_obj.get_read_ptr();
                    const uint32_t mcast_bytes = valid_tile_rows * in0_block_w_gu * x_tile_bytes;
                    // Loopback (INCL_SRC) delivers the owner's own cb_in0_x copy, so the
                    // reader stays its only producer. linked=true orders the valid-sem
                    // multicast behind the data on the same reserved path, as in phase 4.
                    if (mcast_bytes > 0) {
                        noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                            CoreLocalMem<uint32_t>(src_l1),
                            x_stage_obj,
                            mcast_bytes,
                            GRID_X_NOC,
                            {.offset_bytes = 0},
                            {.noc_x_start = in0_mcast_nx_start,
                             .noc_y_start = in0_mcast_ny_start,
                             .noc_x_end = in0_mcast_nx_end,
                             .noc_y_end = in0_mcast_ny_end},
                            /*linked=*/true);
                    }
                    noc.async_writes_flushed();
                    in0_valid_sem.set(IN0_VALID);
                    in0_valid_sem.set_multicast<NocOptions::MCAST_INCL_SRC>(
                        noc, in0_mcast_nx_start, in0_mcast_ny_start, in0_mcast_nx_end, in0_mcast_ny_end, GRID_X_NOC);
                    // Only the ack-wait proves the loopback copy LANDED (see phase 4's step 5);
                    // it also frees the staging slot for this core's next owned block.
                    noc.async_write_barrier();
                    cb_x_tilized_obj.pop_front(g_in0_block_tiles_max);
                    x_stage_obj.push_back(g_in0_block_tiles_max);
                }
                if (!tilize_once && is_in0_sender) {
                    in0_ready_sem.wait(in0_num_receivers);
                    in0_ready_sem.set(0);

                    uint32_t l1_x = x_stage_obj.get_write_ptr();
                    const uint32_t block_start = l1_x;
                    // TILE x only (row-major x takes the tilize_once owner path above).
                    // Rows past count_tiles are NOT valid — they hold uninitialized
                    // DRAM. Skip the read and leave the stale L1 as-is: no FFN stage
                    // reduces across M (tokens), so garbage stays confined to its own
                    // row, and the writer drops every row >= count_tiles (its
                    // `row < count_tiles` guard), so it never reaches the output.
                    for (uint32_t m = 0; m < valid_tile_rows; ++m) {
                        const uint32_t row = this_core_first_row + m;
                        for (uint32_t k = 0; k < in0_block_w_gu; ++k) {
                            const uint32_t col = kb * in0_block_w_gu + k;
                            // x_start_tile_idx offsets into this expert's region
                            // of a shared buffer (0 when x is per-expert).
                            const uint32_t tile_idx = x_start_tile_idx + row * K_gate_tiles + col;
                            noc_read.async_read(
                                x_acc, CoreLocalMem<uint32_t>(l1_x), x_tile_bytes, {.page_id = tile_idx}, {});
                            l1_x += x_tile_bytes;
                        }
                    }
                    noc_read.async_read_barrier();

                    // Multicast only the valid tile-rows (a contiguous prefix from
                    // block_start; see valid_tile_rows).
                    const uint32_t mcast_bytes = valid_tile_rows * in0_block_w_gu * x_tile_bytes;
                    // linked=true keeps the multicast path RESERVED so the in0_valid
                    // sem multicast below travels the SAME path and is delivered
                    // AFTER the data at every receiver. With linked=false the path is
                    // released and the (posted) valid-sem multicast can overtake the
                    // bulk data multicast at a receiver under NoC contention (heavy
                    // fabric load) -> the receiver observes in0_valid, pushes
                    // cb_in0_x, and compute reads STALE x from L1 -> wrong gate/up
                    // matmul output for that core (rare, timing-dependent). A write
                    // barrier does NOT fix this on Blackhole (multicast writes are
                    // posted; no completion ack). Mirrors the phase-4 activated mcast.
                    if (mcast_bytes > 0) {
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(block_start),
                            x_stage_obj,
                            mcast_bytes,
                            in0_num_receivers,
                            {.offset_bytes = 0},
                            {.noc_x_start = in0_mcast_nx_start,
                             .noc_y_start = in0_mcast_ny_start,
                             .noc_x_end = in0_mcast_nx_end,
                             .noc_y_end = in0_mcast_ny_end},
                            /*linked=*/true);
                    }
                    x_stage_obj.push_back(g_in0_block_tiles_max);

                    noc.async_writes_flushed();
                    in0_valid_sem.set(IN0_VALID);
                    in0_valid_sem.set_multicast<NocOptions::DEFAULT>(
                        noc,
                        in0_mcast_nx_start,
                        in0_mcast_ny_start,
                        in0_mcast_nx_end,
                        in0_mcast_ny_end,
                        in0_num_receivers);
                }

                if (is_in1_sender) {
                    if constexpr (writer_mcasts_in1) {
                        // The writer multicasts, so it owns the receivers' ready handshake. This
                        // RISC only needs its own slot back: cb_in1_* is double-buffered, so the
                        // block numbered mc_seq reuses the slot mc_seq-2 used, and THAT block's
                        // multicast must have drained. Waiting on mc_seq-2 rather than mc_seq is
                        // what lets this DRAM read overlap the writer's multicast of the previous
                        // block, which is the whole point.
                        ++mc_seq;
                        if (mc_seq >= 3) {
                            mcast_done_sem.wait_min(mc_seq - 2);
                        }
                    } else {
                        in1_ready_sem.wait(in1_num_receivers);
                        in1_ready_sem.set(0);
                    }

                    // DRAM read gate region first.
                    uint32_t l1_w_gate = cb_in1_gate_obj.get_write_ptr();
                    const uint32_t gate_block_start = l1_w_gate;
                    // N-OOB hidden padding columns (col >= N_gate_tiles_full == down's K_down_tiles)
                    // are left UNWRITTEN: their gate output lands on a down K position the down
                    // matmul never reduces (see the compute's real_k_tiles bound), so the stale L1
                    // is dropped. Mirrors the down-weight K-OOB skip below.
                    const uint32_t gate_col0 = my_nt_gu * per_core_N_gu;
                    const uint32_t gate_col_end =
                        (gate_col0 + per_core_N_gu < N_gate_tiles_full) ? gate_col0 + per_core_N_gu : N_gate_tiles_full;
                    for (uint32_t k = 0; k < in0_block_w_gu; ++k) {
                        GuRuns::read(
                            noc_read,
                            gate_acc,
                            kb * in0_block_w_gu + k,
                            N_gate_tiles_full,
                            gate_col0,
                            gate_col_end,
                            l1_w_gate,
                            gate_tile_bytes);
                        l1_w_gate += per_core_N_gu * gate_tile_bytes;
                    }
                    // `up` slot. LEGACY: reader reads it on NoC 0. UP_SPLIT: writer
                    // already read it on NoC 1; reader just takes the L1 start and
                    // waits on up_done (below) before mcasting.
                    uint32_t up_block_start = 0;
                    if constexpr (reader_mcasts_up) {
                        up_block_start = cb_in1_up_obj.get_write_ptr();
                    }
                    if constexpr (reader_reads_up) {
                        uint32_t l1_w_up = up_block_start;
                        // N-OOB hidden padding columns left unwritten: same rationale as the gate
                        // read above, and `up` shares gate's N split so it shares the bounds.
                        for (uint32_t k = 0; k < in0_block_w_gu; ++k) {
                            GuRuns::read(
                                noc_read,
                                up_acc,
                                kb * in0_block_w_gu + k,
                                N_gate_tiles_full,
                                gate_col0,
                                gate_col_end,
                                l1_w_up,
                                up_tile_bytes);
                            l1_w_up += per_core_N_gu * up_tile_bytes;
                        }
                    }
                    noc_read.async_read_barrier();

                    // IN1_WRITER_MCAST: gate is in L1 -- hand this slot to the writer, which
                    // multicasts it (and `up`, which it read itself) on NoC 1. Signalled BEFORE
                    // the up_done wait below so the writer starts as early as possible.
                    if constexpr (writer_mcasts_in1) {
                        mcast_go_sem.set(mc_seq);
                    }

                    // UP_SPLIT: wait for the writer's NoC-1 `up` read before mcast.
                    if constexpr (up_split) {
                        up_done_sem.wait_min(up_seq);
                    }
                    // GRID_Y == 1: no column receivers — skip mcast/valid-sem; the
                    // locally-read weights go straight to compute via cb_push_back.
                    // IN1_WRITER_MCAST moves this whole multicast to the writer's NoC 1.
                    if (!writer_mcasts_in1 && in1_num_receivers > 0) {
                        const uint32_t gate_block_bytes = g_in1_block_num_tiles * gate_tile_bytes;
                        // The LAST in1 data multicast before the in1_valid sem must
                        // be linked=true so the (posted) valid-sem multicast travels
                        // the SAME reserved path and lands AFTER the data at every
                        // receiver. Otherwise, under NoC contention (heavy fabric
                        // load), the valid sem can overtake the weight data -> the
                        // receiver pushes cb_in1_{gate,up} and compute reads STALE
                        // weights -> wrong matmul output (rare, timing-dependent;
                        // a flush/barrier does not fix posted multicast writes on
                        // Blackhole). Mirrors the phase-4 activated mcast. When `up`
                        // is mcast (LEGACY/UP_SPLIT) it is the last write, so gate
                        // links into it and up holds the path for the sem; in the
                        // retired UP_WRITER_MCAST mode (no up mcast) gate is last and
                        // holds the path itself.
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(gate_block_start),
                            cb_in1_gate_obj,
                            gate_block_bytes,
                            in1_num_receivers,
                            {.offset_bytes = 0},
                            {.noc_x_start = in1_mcast_nx_start,
                             .noc_y_start = in1_mcast_ny_start,
                             .noc_x_end = in1_mcast_nx_end,
                             .noc_y_end = in1_mcast_ny_end},
                            /*linked=*/true);

                        if constexpr (reader_mcasts_up) {
                            const uint32_t up_block_bytes = g_in1_block_num_tiles * up_tile_bytes;
                            noc.async_write_multicast(
                                CoreLocalMem<uint32_t>(up_block_start),
                                cb_in1_up_obj,
                                up_block_bytes,
                                in1_num_receivers,
                                {.offset_bytes = 0},
                                {.noc_x_start = in1_mcast_nx_start,
                                 .noc_y_start = in1_mcast_ny_start,
                                 .noc_x_end = in1_mcast_nx_end,
                                 .noc_y_end = in1_mcast_ny_end},
                                /*linked=*/true);
                        }
                    }
                    cb_in1_gate_obj.push_back(g_in1_block_num_tiles);
                    if constexpr (reader_mcasts_up) {
                        cb_in1_up_obj.push_back(g_in1_block_num_tiles);
                    }
                    if (!writer_mcasts_in1 && in1_num_receivers > 0) {
                        noc.async_writes_flushed();
                        in1_valid_sem.set(IN1_VALID);
                        in1_valid_sem.set_multicast<NocOptions::DEFAULT>(
                            noc,
                            in1_mcast_nx_start,
                            in1_mcast_ny_start,
                            in1_mcast_nx_end,
                            in1_mcast_ny_end,
                            in1_num_receivers);
                    }
                }

                // Step 3: receivers wait for both valid semaphores and push.
                if (tilize_once ? !is_x_owner : !is_in0_sender) {
                    in0_valid_sem.wait(IN0_VALID);
                    x_stage_obj.push_back(g_in0_block_tiles_max);
                }
                if (!is_in1_sender) {
                    in1_valid_sem.wait(IN1_VALID);
                    cb_in1_gate_obj.push_back(g_in1_block_num_tiles);
                    if constexpr (reader_mcasts_up) {
                        cb_in1_up_obj.push_back(g_in1_block_num_tiles);
                    }
                }
                if constexpr (tilize_once) {
                    if (owns_x(kb + kAhead + 2)) {
                        issue_x_rm_block(kb + kAhead + 2);
                    }
                }
            }

            // IN1_WRITER_MCAST: drain the decoupled weight-multicast pipeline before phase 4.
            // in1_ready_sem is SHARED by phase 3 (gate/up mcast) and phase 4 (down mcast):
            // receivers up() it in both. Once the phase-3 multicast runs on the writer it can
            // lag into the window where receivers are already acking for phase 4, and the writer
            // then consumes acks meant for the down multicast -- after which the reader's
            // phase-4 mcast waits forever for acks that were eaten.
            if constexpr (writer_mcasts_in1) {
                if (is_in1_sender) {
                    mcast_done_sem.wait_min(mc_seq);
                }
            }

            // -------- PHASE 4 — down matmul feed via L1 mcast of activated + down weight mcast --
            //
            // For each K-block kb (0..num_blocks_d-1=7), exactly one core in this
            // M-row is the "activated sender": the core at gx == kb. Its
            // cb_activated holds the per_core_M x per_core_N_gu tiles whose
            // hidden-column range matches K-block kb. Sender mcasts those tiles
            // (with loopback to its own L1) to every M-row core's cb_in0_down_full.
            //
            // We compute the mcast destination rectangle from the M-row NoC table
            // once: corners are mrow[0] (top-left) and mrow[GRID_X-1] (bottom-right).
            // Sender NoC addr for the per-K-block ready-sem inc is looked up by
            // index kb from the same table.
            // GRID_X_NOC comes from compile-time arg now (= GRID_X in program factory).
            const uint32_t mrow_first_nx = m_row_noc[0];
            const uint32_t mrow_first_ny = m_row_noc[1];
            const uint32_t mrow_last_nx = m_row_noc[2 * (GRID_X_NOC - 1) + 0];
            const uint32_t mrow_last_ny = m_row_noc[2 * (GRID_X_NOC - 1) + 1];
            constexpr uint32_t ACT_VALID = 1;
            const uint32_t intermed_tile_bytes = cb_in0_down_full_obj.get_tile_size();

            for (uint32_t kb = 0; kb < num_blocks_d; ++kb) {
                const bool is_act_sender = (my_nt_d == kb);

                cb_in1_down_obj.reserve_back(d_in1_block_num_tiles);
                cb_in0_down_full_obj.reserve_back(d_in0_block_num_tiles);

                // DOWN_SPLIT: slot reserved -> release the writer to read the block on NoC 1.
                if constexpr (split_down) {
                    if (is_in1_sender) {
                        ++down_seq;
                        down_go_sem.set(down_seq);
                    }
                }

                // Step 1: receivers ack BOTH senders (in1_down and act) at the
                // top of the K-block iter. The in1_down ack lets the in1_down
                // sender immediately start DRAM reads; the act ack lets the act
                // sender start mcasting as soon as compute pushes cb_activated.
                // Without the early act ack the sender would only see receivers
                // after the in1_down section finishes, serializing the two paths.
                if (!is_in1_sender) {
                    in1_valid_sem.set(0);
                    in1_ready_sem.up(noc, in1_sender_nx, in1_sender_ny, 1);
                }
                if (!is_act_sender) {
                    act_valid_sem.set(0);
                    const uint32_t sender_nx = m_row_noc[2 * kb + 0];
                    const uint32_t sender_ny = m_row_noc[2 * kb + 1];
                    act_ready_sem.up(noc, sender_nx, sender_ny, 1);
                }

                // Step 2: in1_down sender kicks off DRAM reads (NoC 0) without
                // barriering — reads run concurrently with the activated mcast
                // below on NoC 1.
                uint32_t in1_block_start = 0;
                if (is_in1_sender) {
                    in1_ready_sem.wait(in1_num_receivers);
                    in1_ready_sem.set(0);
                    uint32_t l1_w = cb_in1_down_obj.get_write_ptr();
                    in1_block_start = l1_w;
                    // DOWN_SPLIT: only the rows this RISC keeps; the writer reads the rest on
                    // NoC 1 into the upper part of the same slot.
                    // Both OOB directions are left UNWRITTEN.
                    //   * K-OOB (row >= K_down_tiles, reduction dim): the compute bounds its K-loop
                    //     by real_k_tiles, so these are never reduced. Were they reduced, stale L1
                    //     decoding to Inf would NaN every valid output column — the bound is what
                    //     makes the skip safe.
                    //   * N-OOB (col >= N_down_tiles_full, free dim): the output column is dropped
                    //     by the writer's col guard.
                    const uint32_t down_col0 = my_nt_d * per_core_N_d;
                    const uint32_t down_col_end =
                        (down_col0 + per_core_N_d < N_down_tiles_full) ? down_col0 + per_core_N_d : N_down_tiles_full;
                    for (uint32_t k = 0; k < down_split_k; ++k) {
                        const uint32_t row = kb * in0_block_w_d + k;
                        if (row < K_down_tiles) {
                            DRuns::read(
                                noc_read,
                                down_acc,
                                row,
                                N_down_tiles_full,
                                down_col0,
                                down_col_end,
                                l1_w,
                                down_tile_bytes);
                        }
                        l1_w += per_core_N_d * down_tile_bytes;
                    }
                }

                // Step 3: in1_down sender finishes — barrier on the DRAM reads it
                // kicked off in step 2, then mcasts the down-weight block. Reordered
                // BEFORE the activated mcast: the down weight has no compute
                // dependency (DRAM-ready early), so sending it first clears NoC 1 for
                // the compute-gated activated mcast below. Tradeoff: on the one core
                // that is BOTH senders (gy==0 && gx==kb) the DRAM-read barrier is no
                // longer hidden under the activated wait — measure before keeping.
                if (is_in1_sender) {
                    noc_read.async_read_barrier();
                    // DOWN_SPLIT: the writer's block must have landed before it is multicast
                    // (or consumed locally at GRID_Y == 1).
                    if constexpr (split_down) {
                        down_done_sem.wait_min(down_seq);
                    }
                    // GRID_Y == 1: no column receivers — skip mcast/valid-sem; this
                    // core consumes the locally-read down weight directly.
                    if (in1_num_receivers > 0) {
                        const uint32_t block_bytes = d_in1_block_num_tiles * down_tile_bytes;
                        // linked=true so the in1_valid-sem multicast is ordered behind
                        // the weight data on the same reserved path (see the activated
                        // mcast below for the full rationale).
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(in1_block_start),
                            cb_in1_down_obj,
                            block_bytes,
                            in1_num_receivers,
                            {.offset_bytes = 0},
                            {.noc_x_start = in1_mcast_nx_start,
                             .noc_y_start = in1_mcast_ny_start,
                             .noc_x_end = in1_mcast_nx_end,
                             .noc_y_end = in1_mcast_ny_end},
                            /*linked=*/true);
                        noc.async_writes_flushed();

                        in1_valid_sem.set(IN1_VALID);
                        in1_valid_sem.set_multicast<NocOptions::DEFAULT>(
                            noc,
                            in1_mcast_nx_start,
                            in1_mcast_ny_start,
                            in1_mcast_nx_end,
                            in1_mcast_ny_end,
                            in1_num_receivers);
                    }
                }

                // Step 4: activated L1 mcast (sender for this K-block = gx==kb). Runs
                // after the in1_down mcast; starts as soon as compute pushes
                // cb_activated AND the ready acks are in (already done in step 1).
                if (is_act_sender) {
                    // cb_activated carries a FULL max block (constant CB block size —
                    // see adaptive_chunk.hpp), of which only the first per_core_M
                    // (runtime) x in0_block_w_d tiles hold this chunk's real rows. Drain
                    // the whole block but MCAST only the real tiles (#50885). Likewise
                    // cb_in0_down_full is pushed FULL below, and the down matmul
                    // MAC-skips the rows past per_core_M.
                    const uint32_t re_act_tiles = per_core_M * in0_block_w_d;
                    cb_activated_obj.wait_front(act_tiles_max);
                    act_ready_sem.wait(GRID_X_NOC - 1);
                    act_ready_sem.set(0);

                    const uint32_t src_l1 = cb_activated_obj.get_read_ptr();
                    const uint32_t dst_l1 = cb_in0_down_full_obj.get_write_ptr();
                    const uint32_t mcast_bytes = re_act_tiles * intermed_tile_bytes;
                    // linked=true keeps the multicast path RESERVED so the
                    // valid-semaphore multicast below travels the SAME path and is
                    // delivered AFTER the data at every receiver. With linked=false
                    // the path is released and the valid-sem multicast can
                    // overtake the bulk data multicast at a receiver -> the receiver
                    // observes act_valid, pushes cb_in0_down_full, and compute reads
                    // stale L1 -> that core's whole down-matmul output block is wrong
                    // (run-to-run nondeterministic). Path-linking orders the sem behind
                    // the data for free; the alternative, an ack-wait before sending the
                    // sem, would stall this core on every receiver's ack. (The mcast is
                    // non-posted and ack-counted, so an ack-wait also orders it — step 5
                    // needs exactly that for the sender's own loopback copy.) Mirrors the
                    // canonical matmul in0 sender
                    // (reader_bmm_tile_layout_in0_sender_padding.cpp).
                    if (mcast_bytes > 0) {
                        noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                            CoreLocalMem<uint32_t>(src_l1),
                            cb_in0_down_full_obj,
                            mcast_bytes,
                            GRID_X_NOC,
                            {.offset_bytes = 0},
                            {.noc_x_start = mrow_first_nx,
                             .noc_y_start = mrow_first_ny,
                             .noc_x_end = mrow_last_nx,
                             .noc_y_end = mrow_last_ny},
                            /*linked=*/true);
                    }
                    noc.async_writes_flushed();

                    act_valid_sem.set(ACT_VALID);
                    act_valid_sem.set_multicast<NocOptions::MCAST_INCL_SRC>(
                        noc, mrow_first_nx, mrow_first_ny, mrow_last_nx, mrow_last_ny, GRID_X_NOC);

                    cb_activated_obj.pop_front(act_tiles_max);
                }

                // Step 5: receivers wait for both valid sems and push.
                if (!is_act_sender) {
                    act_valid_sem.wait(ACT_VALID);
                } else {
                    // The sender's own copy arrives via the INCL_SRC loopback, so it needs a wait
                    // too. async_writes_flushed() is not one: it polls NIU_MST_NONPOSTED_WR_REQ_SENT
                    // (request left this NIU), not the ack. The mcast is non-posted, so only the
                    // ack-wait proves the data LANDED before this core's compute reads the slot.
                    // Placed after the valid-sem mcast so receivers are not held up; note the
                    // wait is whole-queue, so it also covers that sem mcast's acks, not just
                    // the loopback copy.
                    noc.async_write_barrier();
                }
                cb_in0_down_full_obj.push_back(d_in0_block_num_tiles);

                if (!is_in1_sender) {
                    in1_valid_sem.wait(IN1_VALID);
                }
                cb_in1_down_obj.push_back(d_in1_block_num_tiles);
            }
        }  // end chunk loop
    }  // end per-local-expert loop

    // Semaphore<>::set_multicast (act_valid / in1_valid) is a non-posted write, not an
    // atomic, so an atomic barrier does not wait for its acks. An ack landing after exit
    // is missed by the next kernel's NoC counter snapshot, and that kernel's first write
    // barrier never completes.
    noc.async_full_barrier();
}

#ifdef HYB_NS
}  // namespace HYB_NS
#endif
