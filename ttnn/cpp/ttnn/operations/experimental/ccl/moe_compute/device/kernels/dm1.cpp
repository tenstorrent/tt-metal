// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "moe_ring_common.h"
#include "mz_prof.h"

namespace {
// LOCAL_OUTPUT: the e_t and final-output TensorAccessor args follow the three matmul tensors in the
// compile-time args. They exist only when the mode is on; the disabled form parses the (always
// present) first accessor so the never-taken branch stays well-formed.
template <bool Enable, uint32_t Base>
struct LocalOutputArgs {
    static constexpr auto e_t_args = TensorAccessorArgs<0>();
    static constexpr auto out_args = TensorAccessorArgs<0>();
};
template <uint32_t Base>
struct LocalOutputArgs<true, Base> {
    static constexpr auto e_t_args = TensorAccessorArgs<Base>();
    static constexpr auto out_args = TensorAccessorArgs<e_t_args.next_compile_time_args_offset()>();
};
}  // namespace

void kernel_main() {
    constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") == 1;
    constexpr uint32_t Ht = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t Nt = get_named_compile_time_arg_val("intermediate_tiles");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");

    // Compile time arguments
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    [[maybe_unused]] constexpr uint32_t layer_id = get_named_compile_time_arg_val("layer_id");

    // For synchronization with tilize cores
    constexpr uint32_t metadata_ready_semaphore_id = get_named_compile_time_arg_val("metadata_ready_semaphore_id");
    constexpr uint32_t matmul_chunk_ready_semaphore_id =
        get_named_compile_time_arg_val("matmul_chunk_ready_semaphore_id");
    constexpr uint32_t matmul_chunk_available_semaphore_id =
        get_named_compile_time_arg_val("matmul_chunk_available_semaphore_id");
    constexpr uint32_t per_expert_total_tokens_cb_id = get_named_compile_time_arg_val("per_expert_total_tokens_cb_id");
    constexpr uint32_t tokens_per_chunk = get_named_compile_time_arg_val("tokens_per_chunk");
    constexpr uint32_t tilize_drain_core_noc_x = get_named_compile_time_arg_val("tilize_drain_core_noc_x");
    constexpr uint32_t tilize_drain_core_noc_y = get_named_compile_time_arg_val("tilize_drain_core_noc_y");
    // Pair mode: same decision as dm0, compute and the host (moe_ring::pair_mode_on)
    constexpr bool kPair = moe_ring::pair_mode_on(
        get_named_compile_time_arg_val("mz_pair"), get_named_compile_time_arg_val("mz_flags"), Ht, num_cores);

    // Compile time arguments for writing to sharded output for combine
    constexpr uint32_t tile_height = get_named_compile_time_arg_val("tile_height");
    constexpr uint32_t tile_width = get_named_compile_time_arg_val("tile_width");
    constexpr uint32_t tile_width_size_bytes = get_named_compile_time_arg_val("tile_width_size_bytes");

    constexpr uint32_t combine_shard_width_tiles = get_named_compile_time_arg_val("combine_shard_width_tiles");
    constexpr uint32_t token_expert_row_offset = get_named_compile_time_arg_val("token_expert_row_offset");
    constexpr uint32_t height_shard_dim = get_named_compile_time_arg_val("height_shard_dim");
    constexpr uint32_t width_shard_dim = get_named_compile_time_arg_val("width_shard_dim");
    constexpr uint32_t matmul_combine_sync_semaphore_id =
        get_named_compile_time_arg_val("matmul_combine_sync_semaphore_id");

    // When compute_only=1, the fused selective_reduce_combine path is bypassed: no combine kernels
    // run on the combine cores, but the combine cores' L1 IS still allocated (the matmul output
    // tensor is sharded across the entire compute grid, including combine cores). dm1 still issues
    // its NOC writes to combine-core L1 because the unit test reads slot 4 back via
    // prepare_output_tensor_from_combine_writer. What IS gated off in compute_only: the
    // matmul<->combine semaphore wait/inc (no consumer to coordinate with).
    constexpr bool compute_only = get_named_compile_time_arg_val("compute_only") == 1;

    // LOCAL_OUTPUT (a cluster axis of extent 1): no combine kernels. Each token row slice this core
    // produces goes straight into the final [k, T, H] row-major output, page k * T + t, where (t, k)
    // are the expert's e_t entries (word 0 token id, word 1 k slot) that the tilize drain publishes
    // before it releases the matmul cores; dm1 fetches one chunk's entries per chunk. Only the rows
    // of the experts this device holds are written; the other rows keep what the buffer held.
    constexpr bool local_output = get_named_compile_time_arg_val("local_output") == 1;
    // The matmul<->combine handshake exists only when combine kernels are built.
    constexpr bool has_combine = !compute_only && !local_output;

    // Posted writes for matmul->combine output: in production, the matmul<->combine semaphore
    // handshake (noc_async_write barrier of `combine_semaphore_inc`) provides receiver-side
    // ordering, so posted writes are safe + faster. In compute_only there is no consumer to
    // coordinate with, and on Blackhole the host can read matmul_output_tensor before posted
    // writes have committed in destination L1 -> uninitialized bf16 -> NaN/Inf in PCC.
    // Use non-posted writes + ACK barrier in compute_only to guarantee destination commit.
    constexpr bool kPostedWrite = has_combine;

    std::array<uint32_t, 2 * height_shard_dim * width_shard_dim> output_shard_core_map = OUTPUT_SHARD_CORE_MAP;

    constexpr auto w0_w1_args = TensorAccessorArgs<0>();
    constexpr auto w2_args = TensorAccessorArgs<w0_w1_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto out_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();
    using LoArgs = LocalOutputArgs<local_output, out_args.next_compile_time_args_offset()>;

    // Run-time arguments
    uint32_t argidx = 0;
    [[maybe_unused]] const auto dram_bank_id = get_arg_val<uint32_t>(argidx++);
    const auto vchannel = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto w0_w1_addr = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto w2_addr = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto out_addr = get_arg_val<uint32_t>(argidx++);
    const auto ring_semaphore_id = get_arg_val<uint32_t>(argidx++);
    const auto ring_core_id = get_arg_val<uint32_t>(argidx++);
    const auto ring_neighbor_physical_x = get_arg_val<uint32_t>(argidx++);
    const auto ring_neighbor_physical_y = get_arg_val<uint32_t>(argidx++);
    MZ_TS("D1_ID", MZ_PACK(ring_core_id, (ring_neighbor_physical_x << 16) | ring_neighbor_physical_y));
    // LOCAL_OUTPUT: the final output and e_t addresses trail dm0's num_banks-entry shard_to_bank table.
    uint32_t local_output_addr = 0;
    uint32_t e_t_addr = 0;
    if constexpr (local_output) {
        constexpr uint32_t num_banks = get_named_compile_time_arg_val("num_banks");
        argidx += num_banks;
        local_output_addr = get_arg_val<uint32_t>(argidx++);
        e_t_addr = get_arg_val<uint32_t>(argidx++);
    }

    Noc noc_obj(noc_index);
    Noc noc1_obj(1);

    // CBs
    constexpr auto cb_s2c_in_id = tt::CBIndex::c_0;     // tilize_output_cb_id
    constexpr auto cb_r2c_w0_w1_id = tt::CBIndex::c_3;  // cb_r2c_w0
    constexpr auto cb_c2w_rdy_id = tt::CBIndex::c_4;
    constexpr auto cb_w2c_rdy_id = tt::CBIndex::c_5;
    constexpr auto cb_s2c_in2_id = tt::CBIndex::c_6;
    constexpr auto cb_w2c_md_id = tt::CBIndex::c_7;

    // CB Aliases
    constexpr auto cb_c2s_out_id = tt::CBIndex::c_1;  // matmul_writer_cb_id
    constexpr auto cb_r2c_w2_id = tt::CBIndex::c_3;   // reuse cb_r2c_w0_w1

    // CircularBuffer typed wrappers
    CircularBuffer cb_s2c_in(cb_s2c_in_id);
    CircularBuffer cb_c2w_rdy(cb_c2w_rdy_id);
    CircularBuffer cb_w2c_rdy(cb_w2c_rdy_id);
    CircularBuffer cb_s2c_in2(cb_s2c_in2_id);
    CircularBuffer cb_w2c_md(cb_w2c_md_id);
    CircularBuffer cb_c2s_out(cb_c2s_out_id);
    CircularBuffer cb_per_expert_total_tokens(per_expert_total_tokens_cb_id);

    // Tile sizes
    constexpr uint32_t in_tile_size = get_tile_size(cb_s2c_in_id);
    constexpr uint32_t w0_w1_tile_size = get_tile_size(cb_r2c_w0_w1_id);
    constexpr uint32_t w2_tile_size = get_tile_size(cb_r2c_w2_id);
    constexpr uint32_t in2_tile_size = get_tile_size(cb_s2c_in2_id);

    // Pre-computed shard lookup tables — same LUT definitions as compute.cpp.
    constexpr auto shard_tiles_lut = moe_ring::make_shard_lut<Nt, num_cores>();
    constexpr auto w2_shard_tiles_lut = moe_ring::make_w2_shard_lut<Ht, Nt, num_cores>();
    constexpr auto w2_offset_lut = moe_ring::make_w2_offset_lut<Ht, Nt, num_cores>();

    // Constants for MoE — derived from compile-time shape args
    constexpr uint32_t num_w0_w1_tiles_h = Ht;
    [[maybe_unused]] const uint32_t num_w0_w1_tiles_w = shard_tiles_lut[ring_core_id];
    [[maybe_unused]] const uint32_t num_w2_tiles_w = w2_shard_tiles_lut[ring_core_id];

    using Cfg = moe_ring::MoeRingConfig<Ht, Nt, num_cores, has_bias>;

    // constants needed for writing to combine sharded output
    constexpr uint32_t shard_offset_per_expert_bytes =
        token_expert_row_offset * combine_shard_width_tiles * tile_width_size_bytes;
    cb_s2c_in.reserve_back(1);
    const uint32_t output_base_l1_addr = cb_s2c_in.get_write_ptr();
    cb_s2c_in.push_back(1);
    constexpr uint32_t source_width_tiles = Cfg::w2_tiles_per_expert_w;
    const uint32_t output_width_tiles_core = w2_shard_tiles_lut[ring_core_id];
    const uint32_t width_tile_base = w2_offset_lut[ring_core_id];
    // Combine columns this core's w2 width slice feeds; empty when the slice is (moe_ring_common.h).
    // Must match the per-combine-core contributor lists built by the program factory.
    const uint32_t combine_col_begin = moe_ring::w2_combine_col_begin(width_tile_base, combine_shard_width_tiles);
    const uint32_t combine_col_end =
        moe_ring::w2_combine_col_end(width_tile_base, output_width_tiles_core, combine_shard_width_tiles);
    const uint32_t num_combine_cols = combine_col_end - combine_col_begin;
    Semaphore<> combine_sem(matmul_combine_sync_semaphore_id);
    // Device 2.0 migration: legacy primitive retained: raw L1 semaphore address used as the
    // base for multicast destination addresses (safe_get_noc_addr below)
    const auto combine_semaphore_addr = get_semaphore(matmul_combine_sync_semaphore_id);

    // LOCAL_OUTPUT geometry: this core's slice of every token row is output_width_tiles_core tiles of
    // the hidden dim starting at tile width_tile_base; the map scratch holds one e_t entry per token
    // of the current chunk.
    [[maybe_unused]] constexpr uint32_t total_tokens = get_named_compile_time_arg_val("total_tokens");
    [[maybe_unused]] constexpr uint32_t e_t_entry_size = get_named_compile_time_arg_val("e_t_entry_size");
    [[maybe_unused]] constexpr uint32_t e_t_entry_words = e_t_entry_size / sizeof(uint32_t);
    static_assert(e_t_entry_size >= 2 * sizeof(uint32_t), "an e_t entry holds the token id and the k slot");
    [[maybe_unused]] const uint32_t local_output_row_bytes = output_width_tiles_core * tile_width_size_bytes;
    [[maybe_unused]] const uint32_t local_output_col_offset_bytes = width_tile_base * tile_width_size_bytes;
    uint32_t local_output_map_addr = 0;
    if constexpr (local_output) {
        CircularBuffer cb_local_output_map(get_named_compile_time_arg_val("local_output_map_cb_id"));
        cb_local_output_map.reserve_back(1);
        local_output_map_addr = cb_local_output_map.get_write_ptr();
    }

    //-------------------------------------------------------------------------
    // Ring setup
    //-------------------------------------------------------------------------
    constexpr uint32_t num_a2a_steps_per_iter = num_cores;

    constexpr uint32_t tiles_per_step = Cfg::in2_tiles_per_step;

    //-------------------------------------------------------------------------
    // Ring NoC setup
    //-------------------------------------------------------------------------
    Semaphore<> ring_sem(ring_semaphore_id);
    uint32_t semaphore_addr = get_semaphore(ring_semaphore_id);
    // Device 2.0 migration: legacy primitive retained: precomposed uint64_t NoC address
    const uint64_t neighbor_semaphore_noc_addr =
        get_noc_addr(ring_neighbor_physical_x, ring_neighbor_physical_y, semaphore_addr);

    // Size of each transfer in bytes
    constexpr uint32_t a2a_xfer_bytes_per_step = tiles_per_step * in2_tile_size;

    // Split each A2A transfer into max-burst packets plus a smaller remainder.
    constexpr uint32_t noc_max_burst_bytes = get_named_compile_time_arg_val("noc_max_burst_bytes");
    constexpr uint32_t max_tiles_per_burst = noc_max_burst_bytes / in2_tile_size;
    constexpr uint32_t a2a_full_packets = tiles_per_step / max_tiles_per_burst;
    constexpr uint32_t a2a_full_packet_size = max_tiles_per_burst * in2_tile_size;
    constexpr uint32_t a2a_remainder_tiles = tiles_per_step % max_tiles_per_burst;
    constexpr uint32_t a2a_remainder_size = a2a_remainder_tiles * in2_tile_size;

    // Source and destination addresses for the all2all
    const uint32_t local_base_addr = cb_s2c_in2.get_write_ptr();
    // Device 2.0 migration: legacy primitive retained: precomposed uint64_t NoC address
    const uint64_t neighbor_base_addr =
        get_noc_addr(ring_neighbor_physical_x, ring_neighbor_physical_y, local_base_addr);

    // Precompute buffer offsets
    uint32_t LOCAL_BUFFER_OFFSET[num_a2a_steps_per_iter];
    for (uint32_t i = 0; i < num_a2a_steps_per_iter; ++i) {
        LOCAL_BUFFER_OFFSET[i] = local_base_addr + i * a2a_xfer_bytes_per_step;
    }
    uint32_t semaphore_value = 0;
    // Pair mode: row B's pieces live in c_22 at the same slot offsets as row A's in c_6, and c_22 has one L1 address
    // on every ring core like c_6, so a piece's row B copy is its row A addresses (local and neighbour) plus this.
    [[maybe_unused]] uint32_t pair_b_delta = 0;
    if constexpr (kPair) {
        CircularBuffer cb_s2c_in2b(tt::CBIndex::c_22);
        pair_b_delta = cb_s2c_in2b.get_write_ptr() - local_base_addr;
    }

    //-------------------------------------------------------------------------
    // Init synchronization with tilize cores
    //-------------------------------------------------------------------------

    // Receive number of tokens per expert from the tilize cores
    Semaphore<> metadata_ready_sem(metadata_ready_semaphore_id);
    metadata_ready_sem.wait_min(1);

    // Signal to the compute core that num_tokens_per_expert has arrived.
    // We also use this CB to transfer (from the writer to compute) 2 semaphore addresses:
    // - 0: address of L1 page (CB) used to send metadata (number of tokens per expert)
    // - 1: address of semaphore used to notify matmuls cores that tilized chunks have arrived

    // Read per-expert token counts from CB
    const auto num_tokens_per_expert_addr = cb_per_expert_total_tokens.get_read_ptr();
    volatile tt_l1_ptr uint32_t* num_tokens_per_expert_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(num_tokens_per_expert_addr);

    cb_w2c_md.reserve_back(2);
    volatile tt_l1_ptr uint32_t* cb_w2c_md_write_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_w2c_md.get_write_ptr());
    cb_w2c_md_write_ptr[0] = num_tokens_per_expert_addr;
    cb_w2c_md_write_ptr[1] = get_semaphore(matmul_chunk_ready_semaphore_id);
    cb_w2c_md.push_back(2);

    // Precompute NUM_CHUNKS_PER_EXPERT
    uint32_t NUM_TOKENS_PER_EXPERT[num_experts];
    uint32_t NUM_CHUNKS_PER_EXPERT[num_experts];
    for (uint32_t expert_id = 0; expert_id < num_experts; ++expert_id) {
        uint32_t num_tokens = num_tokens_per_expert_ptr[expert_id];
        NUM_TOKENS_PER_EXPERT[expert_id] = num_tokens;
        NUM_CHUNKS_PER_EXPERT[expert_id] = moe_ring::detail::div_up(num_tokens, tokens_per_chunk);
    }

    // MZ_FLAGS bit 10 (decoupled ring): dm1 forwards each in2 piece as soon as it arrives instead of after compute
    // popped the previous ring token, and hands compute its tokens without blocking. Bit 11 (with bit 10) makes the
    // ring bidirectional: slots 1..kFwd arrive from the upstream core, slots kFwd+1..num_cores-1 from the downstream
    // core, so the longest chain is kFwd hops instead of num_cores - 1. Compute still consumes the slots in order
    // 0..num_cores-1 (same accumulation order as the stock ring).
    // The ring semaphore packs the counters (fields below): pieces received from upstream, pieces received from
    // downstream, and credits = chunks a neighbour has finished reading. A core writes a neighbour's in2 slots for
    // chunk c only after that neighbour's credit for chunk c - 1; the 1-page token CB gave that ordering before.
    // No piece goes back to the core it came from, so every slot is written once per chunk.
    constexpr bool mz_dec = (get_named_compile_time_arg_val("mz_flags") & 1024u) != 0;
    constexpr bool mz_bidir = mz_dec && (get_named_compile_time_arg_val("mz_flags") & 2048u) != 0;
    constexpr uint32_t kFwd = mz_bidir ? num_cores / 2 : num_cores - 1;  // slots delivered by the upstream core
    constexpr uint32_t kBwd = num_cores - 1 - kFwd;                      // slots delivered by the downstream core
    // Fields: [0, kFieldF) pieces from upstream, [kShiftB, +kFieldB) pieces from downstream, then credits from the
    // downstream core (gate writes to it), then credits from the upstream core (top field, gates writes to it).
    constexpr uint32_t kFieldF = mz_bidir ? 10 : 20;
    constexpr uint32_t kFieldB = mz_bidir ? 10 : 0;
    constexpr uint32_t kShiftB = kFieldF;
    constexpr uint32_t kShiftCdn = kShiftB + kFieldB;
    constexpr uint32_t kFieldC = mz_bidir ? 6 : 12;
    constexpr uint32_t kShiftCup = mz_bidir ? kShiftCdn + kFieldC : 0;  // unused without backward sends
    constexpr uint32_t kMaskF = (1u << kFieldF) - 1;
    constexpr uint32_t kMaskB = (1u << (kFieldB == 0 ? 1 : kFieldB)) - 1;
    constexpr uint32_t kMaskC = (1u << kFieldC) - 1;
    uint32_t dec_total_chunks = 0;
    for (uint32_t expert_id = 0; expert_id < num_experts; ++expert_id) {
        dec_total_chunks += NUM_CHUNKS_PER_EXPERT[expert_id];
    }
    if constexpr (kPair) {
        // The decoupled rings exchange (and credit) once per pass: count passes.
        dec_total_chunks = 0;
        for (uint32_t expert_id = 0; expert_id < num_experts; ++expert_id) {
            dec_total_chunks += moe_ring::num_passes<kPair>(NUM_CHUNKS_PER_EXPERT[expert_id]);
        }
    }
    // Every counter must stay inside its field; otherwise the stock ring runs (same decision on every core).
    const bool dec_on =
        mz_dec && dec_total_chunks * kFwd <= kMaskF && dec_total_chunks * kBwd <= kMaskB && dec_total_chunks <= kMaskC;
    uint64_t dec_up_sem_noc_addr = 0, dec_up_base_noc_addr = 0;
    if constexpr (mz_dec) {
        constexpr uint32_t dec_num_banks = get_named_compile_time_arg_val("num_banks");
        // Ring coordinates by ring position trail the bank table (and the local-output addresses).
        const uint32_t dec_coord_args = 9 + dec_num_banks + (local_output ? 2 : 0);
        const uint32_t up = (ring_core_id == 0) ? num_cores - 1 : ring_core_id - 1;
        const uint32_t up_x = get_arg_val<uint32_t>(dec_coord_args + 2 * up);
        const uint32_t up_y = get_arg_val<uint32_t>(dec_coord_args + 2 * up + 1);
        dec_up_sem_noc_addr = get_noc_addr(up_x, up_y, semaphore_addr);
        dec_up_base_noc_addr = get_noc_addr(up_x, up_y, local_base_addr);
    }
    volatile tt_l1_ptr uint32_t* dec_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(semaphore_addr);
    uint32_t dec_chunk = 0;

    // MZ_FLAGS bits 16..18 = J >= 2 (with bit 10, without bit 11): jump ring, every hop in the ring direction. A core
    // sends its own piece to the J cores after it; a piece that lands in a slot that is a multiple of J goes on to the
    // next J cores. The longest chain is ceil((num_cores - 1) / J) hops instead of num_cores - 1. Slot s still holds
    // the piece of the core s positions upstream, so compute's order is unchanged.
    // Semaphore fields, reset every chunk by this core: field d - 1 counts the pieces from the core d positions
    // upstream (one sender per field, so they land in order: slots d, J + d, 2J + d, ...), the top field counts the
    // credits of the J downstream cores.
    constexpr uint32_t kJump = (get_named_compile_time_arg_val("mz_flags") >> 16) & 7u;
    constexpr bool mz_jump = mz_dec && !mz_bidir && kJump >= 2;
    constexpr uint32_t kJ = mz_jump ? kJump : 1u;
    constexpr uint32_t kJLand = (num_cores - 2) / kJ + 1;  // forwarding slots k * J <= num_cores - 2 (k = 0: own piece)
    constexpr uint32_t kJBits = [] {
        uint32_t b = 1;
        while ((1u << b) <= (kJLand > kJ ? kJLand : kJ)) {
            ++b;
        }
        return b;
    }();
    constexpr uint32_t kJCreditShift = kJ * kJBits;
    static_assert(!mz_jump || kJCreditShift + kJBits <= 32, "jump ring fields exceed the semaphore word");
    static_assert(!mz_jump || kJ < num_cores, "jump distance must be below the ring size");
    constexpr uint32_t kJFieldMask = (1u << kJBits) - 1;
    // Arrivals of one chunk, packed like the fields: from distance d, the slots k * J + d <= num_cores - 1.
    constexpr uint32_t kJArrivals = [] {
        uint32_t packed = 0;
        for (uint32_t d = 1; d <= kJ; ++d) {
            uint32_t n = 0;
            for (uint32_t k = 0; k < kJLand; ++k) {
                n += (k * kJ + d <= num_cores - 1) ? 1u : 0u;
            }
            packed += n << ((d - 1) * kJBits);
        }
        return packed;
    }();
    [[maybe_unused]] uint64_t jump_dst[kJ], jump_dn_sem[kJ], jump_up_sem[kJ], jump_own_sem = 0;
    if constexpr (mz_jump) {
        constexpr uint32_t j_num_banks = get_named_compile_time_arg_val("num_banks");
        const uint32_t j_coord_args = 9 + j_num_banks + (local_output ? 2 : 0);
        for (uint32_t d = 1; d <= kJ; ++d) {
            const uint32_t dn = (ring_core_id + d) % num_cores;
            const uint32_t up = (ring_core_id + num_cores - d) % num_cores;
            const uint32_t dn_x = get_arg_val<uint32_t>(j_coord_args + 2 * dn);
            const uint32_t dn_y = get_arg_val<uint32_t>(j_coord_args + 2 * dn + 1);
            jump_dst[d - 1] = get_noc_addr(dn_x, dn_y, local_base_addr);
            jump_dn_sem[d - 1] = get_noc_addr(dn_x, dn_y, semaphore_addr);
            jump_up_sem[d - 1] = get_noc_addr(
                get_arg_val<uint32_t>(j_coord_args + 2 * up),
                get_arg_val<uint32_t>(j_coord_args + 2 * up + 1),
                semaphore_addr);
        }
        jump_own_sem = get_noc_addr(
            get_arg_val<uint32_t>(j_coord_args + 2 * ring_core_id),
            get_arg_val<uint32_t>(j_coord_args + 2 * ring_core_id + 1),
            semaphore_addr);
    }

    // Tilize core we signal to that tilize cores can send another chunk of tiles
    // Device 2.0 migration: legacy primitive retained: precomposed uint64_t NoC address
    uint64_t matmul_chunk_available_semaphore_noc_addr = get_noc_addr(
        tilize_drain_core_noc_x, tilize_drain_core_noc_y, get_semaphore(matmul_chunk_available_semaphore_id));

    // Signal to combine cores that chunk is available
    auto combine_semaphore_inc = [&](const uint32_t inc = 1) {
        for (uint32_t x = combine_col_begin; x < combine_col_end; ++x) {
            for (uint32_t y = 0; y < height_shard_dim; ++y) {
                const uint32_t idx = x + y * width_shard_dim;
                const uint64_t dest_sem_noc_addr = safe_get_noc_addr(
                    output_shard_core_map[2 * idx],
                    output_shard_core_map[2 * idx + 1],
                    combine_semaphore_addr,
                    /*noc_id=*/1);
                noc_semaphore_inc</*posted=*/true>(dest_sem_noc_addr, inc, /*noc_id=*/1, vchannel);
            }
        }
        noc1_obj.async_writes_flushed<NocOptions::POSTED>();
    };

    //-------------------------------------------------------------------------
    // Expert loop
    //-------------------------------------------------------------------------
    bool output_buffer_idx = 0;
    // both sections of the double buffer are initially free
    uint32_t combine_semaphore_val = 0;
    for (uint32_t expert_id = 0; expert_id < num_experts; ++expert_id) {
        const uint32_t num_expert_chunks = NUM_CHUNKS_PER_EXPERT[expert_id];
        const uint32_t active_tokens = NUM_TOKENS_PER_EXPERT[expert_id];
        const uint32_t tokens_per_height_shard_chunk = active_tokens / height_shard_dim;
        const uint32_t tokens_per_height_shard_rem = active_tokens % height_shard_dim;
        const uint32_t output_buffer_offset_bytes = shard_offset_per_expert_bytes * output_buffer_idx;

        uint32_t dest_height_shard_start = 0;
        uint32_t shard_row_start = 0;

        // required to prevent a race with combine writer (only relevant in production:
        // compute_only and local_output have no combine writer to coordinate with).
        if constexpr (has_combine) {
            if (num_expert_chunks == 0) {
                combine_sem.wait(combine_semaphore_val);
            }
        }

        for (uint32_t chunk = 0; chunk < num_expert_chunks; ++chunk) {
            uint32_t num_tokens_block = std::min(tile_height, active_tokens - chunk * tile_height);
            // Pair mode: one loop iteration per pass; a 2-chunk pass rings both row tiles and writes up to 64 rows.
            [[maybe_unused]] uint32_t pass_n = 1;
            if constexpr (kPair) {
                pass_n = moe_ring::pass_chunks<kPair>(chunk, num_expert_chunks);
                num_tokens_block = std::min(pass_n * tile_height, active_tokens - chunk * tile_height);
            }
            if constexpr (local_output) {
                // Fetch this chunk's (token id, k slot) e_t entries; the read completes under the ring
                // A2A below and is waited for right before the output writes. A core with an empty w2
                // slice (hidden_tiles < ring size) owns no output columns and neither reads nor writes.
                if (output_width_tiles_core > 0) {
                    const auto e_t_accessor = TensorAccessor(LoArgs::e_t_args, e_t_addr);
                    noc_async_read(
                        e_t_accessor.get_noc_addr(expert_id, chunk * tile_height * e_t_entry_size, /*noc=*/1),
                        local_output_map_addr,
                        num_tokens_block * e_t_entry_size,
                        /*noc=*/1);
                }
            }

            // Device 2.0 migration: legacy primitives retained: state-machine setup
            // (noc_async_write_one_packet_set_state, noc_inline_dw_write_set_state) has no
            // Device 2.0 wrappers
            if constexpr (a2a_full_packets == 0 || a2a_remainder_tiles == 0) {
                // Set only once here if there is only 1 type of packet: either all full with none partial, or none full
                // with one partial
                noc_async_write_one_packet_set_state</*posted=*/true>(
                    neighbor_base_addr,
                    a2a_full_packets > 0 ? a2a_full_packet_size : a2a_remainder_size,
                    /*noc=*/1,
                    vchannel);
            }
            // Set state for the semaphore write
#if !defined(ARCH_BLACKHOLE)
            // WH: keep original stateful path (BH does NOT support stateful inline-write to L1
            // per dataflow_api.h:2140,2181 -- handled in the per-iteration block below).
            noc_inline_dw_write_set_state</*posted=*/true, /*set_val=*/false>(
                neighbor_semaphore_noc_addr,
                /*val=*/0,
                /*be=*/0xF,
                /*cmd_buf=*/write_at_cmd_buf,
                /*noc=*/1,
                vchannel);
#endif

            // Wait for compute core to tell us that all mm01 data is ready
            uint32_t mz_a = MZ_WALL(), mz_ringw = 0;
            cb_c2w_rdy.wait_front(1);
            cb_c2w_rdy.pop_front(1);
            MZ_TS("D1_C2W", MZ_WALL() - mz_a);

            // MZ_FLAGS bit 2 (experiment): ALL-GATHER by multicast instead of the ring. Slot k of cb_s2c_in2 holds the
            // piece of ring core k (compute packs its own piece to slot ring_core_id and reads source core q from slot
            // q). Every core multicasts its piece to the same slot of all cores of the matmul bounding box (non-posted,
            // barrier = acked), then increments the ring semaphore of every other ring core by one; a core proceeds
            // when the other num_cores - 1 increments of this chunk arrived and releases compute with ONE token.
            constexpr bool mz_ag = (get_named_compile_time_arg_val("mz_flags") & 4u) != 0;
            if constexpr (mz_ag) {
                constexpr uint32_t ag_bb_x0 = get_named_compile_time_arg_val("ag_bb_x0");
                constexpr uint32_t ag_bb_y0 = get_named_compile_time_arg_val("ag_bb_y0");
                constexpr uint32_t ag_bb_x1 = get_named_compile_time_arg_val("ag_bb_x1");
                constexpr uint32_t ag_bb_y1 = get_named_compile_time_arg_val("ag_bb_y1");
                constexpr uint32_t ag_bb_dests = get_named_compile_time_arg_val("ag_bb_dests");
                constexpr uint32_t ag_num_banks = get_named_compile_time_arg_val("num_banks");
                const uint32_t ag_args = 9 + ag_num_banks + (local_output ? 2 : 0);
                const uint32_t slot_l1 = local_base_addr + ring_core_id * a2a_xfer_bytes_per_step;
                if constexpr ((get_named_compile_time_arg_val("mz_flags") & 8u) != 0) {
                    // bit 3: UNICAST variant: posted writes of the piece to every other ring core (cyclic order
                    // starting after this core, so the senders do not all hit the same core first), each followed by a
                    // semaphore increment on the same core (same path, in order)
                    for (uint32_t j = 1; j < num_cores; ++j) {
                        uint32_t k = ring_core_id + j;
                        k = (k >= num_cores) ? k - num_cores : k;
                        const uint32_t px = get_arg_val<uint32_t>(ag_args + 2 * k);
                        const uint32_t py = get_arg_val<uint32_t>(ag_args + 2 * k + 1);
                        uint32_t off = 0;
                        for (uint32_t pkt = 0; pkt < a2a_full_packets; ++pkt) {
                            noc_async_write_one_packet_set_state</*posted=*/true>(
                                get_noc_addr(px, py, slot_l1 + off), a2a_full_packet_size, /*noc=*/1, vchannel);
                            noc_async_write_one_packet_with_state</*posted=*/true>(slot_l1 + off, slot_l1 + off);
                            off += a2a_full_packet_size;
                        }
                        if constexpr (a2a_remainder_tiles > 0) {
                            noc_async_write_one_packet_set_state</*posted=*/true>(
                                get_noc_addr(px, py, slot_l1 + off), a2a_remainder_size, /*noc=*/1, vchannel);
                            noc_async_write_one_packet_with_state</*posted=*/true>(slot_l1 + off, slot_l1 + off);
                        }
                        noc_semaphore_inc</*posted=*/true>(
                            get_noc_addr(px, py, semaphore_addr), 1, /*noc_id=*/1, vchannel);
                    }
                } else {
                    const uint64_t mc_dst = get_noc_multicast_addr(
                        ag_bb_x1, ag_bb_y1, ag_bb_x0, ag_bb_y0, slot_l1, 1);  // NOC1: swapped corners
                    noc_async_write_multicast(slot_l1, mc_dst, a2a_xfer_bytes_per_step, ag_bb_dests, false, 1);
                    noc1_obj.async_write_barrier();
                    for (uint32_t k = 0; k < num_cores; ++k) {
                        if (k != ring_core_id) {
                            const uint32_t px = get_arg_val<uint32_t>(ag_args + 2 * k);
                            const uint32_t py = get_arg_val<uint32_t>(ag_args + 2 * k + 1);
                            noc_semaphore_inc</*posted=*/true>(
                                get_noc_addr(px, py, semaphore_addr), 1, /*noc_id=*/1, vchannel);
                        }
                    }
                }
                noc1_obj.async_writes_flushed<NocOptions::POSTED>();
                semaphore_value += num_cores - 1;
                mz_a = MZ_WALL();
                ring_sem.wait_min(semaphore_value);
                mz_ringw += MZ_WALL() - mz_a;
                cb_w2c_rdy.reserve_back(1);
                cb_w2c_rdy.push_back(1);
            }

            static_assert(
                !mz_dec || Cfg::num_a2a_iters == 1 || (get_named_compile_time_arg_val("mz_flags") & 1u) != 0,
                "decoupled ring rotates the pieces once per chunk");
            if (mz_jump && !mz_ag && dec_on) {
                // Same send as below: data, then the counter increment behind it on the same NoC and VC.
                auto send =
                    [&](uint64_t dst_base, uint64_t dst_sem, uint32_t src_slot, uint32_t dst_slot, uint32_t inc) {
                        const uint32_t src = LOCAL_BUFFER_OFFSET[src_slot];
                        const uint32_t dst = LOCAL_BUFFER_OFFSET[dst_slot];
                        uint32_t off = 0;
                        if constexpr (a2a_full_packets > 0) {
                            noc_async_write_one_packet_set_state</*posted=*/true>(
                                dst_base, a2a_full_packet_size, /*noc=*/1, vchannel);
                            for (uint32_t pkt = 0; pkt < a2a_full_packets; ++pkt) {
                                noc_async_write_one_packet_with_state</*posted=*/true>(src + off, dst + off);
                                off += a2a_full_packet_size;
                            }
                        }
                        if constexpr (a2a_remainder_tiles > 0) {
                            noc_async_write_one_packet_set_state</*posted=*/true>(
                                dst_base, a2a_remainder_size, /*noc=*/1, vchannel);
                            noc_async_write_one_packet_with_state</*posted=*/true>(src + off, dst + off);
                        }
                        if constexpr (kPair) {
                            if (pass_n == 2) {
                                // Row B's copy of the piece, also ahead of the counter increment: the piece count
                                // per slot is unchanged.
                                const uint32_t src_b = src + pair_b_delta;
                                const uint32_t dst_b = dst + pair_b_delta;
                                uint32_t off_b = 0;
                                if constexpr (a2a_full_packets > 0) {
                                    noc_async_write_one_packet_set_state</*posted=*/true>(
                                        dst_base, a2a_full_packet_size, /*noc=*/1, vchannel);
                                    for (uint32_t pkt = 0; pkt < a2a_full_packets; ++pkt) {
                                        noc_async_write_one_packet_with_state</*posted=*/true>(
                                            src_b + off_b, dst_b + off_b);
                                        off_b += a2a_full_packet_size;
                                    }
                                }
                                if constexpr (a2a_remainder_tiles > 0) {
                                    noc_async_write_one_packet_set_state</*posted=*/true>(
                                        dst_base, a2a_remainder_size, /*noc=*/1, vchannel);
                                    noc_async_write_one_packet_with_state</*posted=*/true>(
                                        src_b + off_b, dst_b + off_b);
                                }
                            }
                        }
                        noc_semaphore_inc</*posted=*/true>(dst_sem, inc, /*noc_id=*/1, vchannel);
                    };
                mz_a = MZ_WALL();
                if (dec_chunk > 0) {
                    // The J downstream cores finished reading the previous chunk's slots.
                    while (((*dec_sem_ptr >> kJCreditShift) & kJFieldMask) < kJ) {
                        invalidate_l1_cache();
                    }
                    noc_semaphore_inc(jump_own_sem, 0u - (kJ << kJCreditShift), /*noc_id=*/1, vchannel);
                    noc_async_atomic_barrier(1);
                }
                // land: next forwarding slot index (slot land * J); tok / td / tidx: next slot handed to compute, the
                // distance it comes from and its rank among that sender's pieces.
                uint32_t land = 0, tok = 0, td = 1, tidx = 1;
                while (land < kJLand || tok < num_cores) {
                    invalidate_l1_cache();
                    const uint32_t v = *dec_sem_ptr;
                    if (land < kJLand && (land == 0 || ((v >> ((kJ - 1) * kJBits)) & kJFieldMask) >= land)) {
                        const uint32_t s = land * kJ;
                        for (uint32_t d = 1; d <= kJ && s + d <= num_cores - 1; ++d) {
                            send(jump_dst[d - 1], jump_dn_sem[d - 1], s, s + d, 1u << ((d - 1) * kJBits));
                        }
                        ++land;
                    }
                    while (tok < num_cores && cb_w2c_rdy.pages_reservable_at_back(1)) {
                        if (tok > 0 && ((v >> ((td - 1) * kJBits)) & kJFieldMask) < tidx) {
                            break;
                        }
                        cb_w2c_rdy.reserve_back(1);
                        cb_w2c_rdy.push_back(1);
                        if (tok > 0 && ++td > kJ) {
                            td = 1;
                            ++tidx;
                        }
                        ++tok;
                    }
                }
                noc1_obj.async_writes_flushed<NocOptions::POSTED>();
                // Every piece of this chunk has landed (compute holds the last token): clear the arrival fields.
                noc_semaphore_inc(jump_own_sem, 0u - kJArrivals, /*noc_id=*/1, vchannel);
                noc_async_atomic_barrier(1);
                mz_ringw += MZ_WALL() - mz_a;
                if constexpr ((get_named_compile_time_arg_val("mz_flags") & 2u) == 0) {
                    for (uint32_t i = 1; i < Cfg::num_a2a_iters; ++i) {
                        for (uint32_t t = 0; t < num_cores; ++t) {
                            cb_w2c_rdy.reserve_back(1);
                            cb_w2c_rdy.push_back(1);
                        }
                    }
                }
            } else if (!mz_ag && dec_on) {
                // Sends piece `src_slot` to slot `dst_slot` of a neighbour, then bumps one of its counters; the
                // increment travels behind the data on the same NoC and VC.
                auto send =
                    [&](uint64_t dst_base, uint64_t dst_sem, uint32_t src_slot, uint32_t dst_slot, uint32_t inc) {
                        const uint32_t src = LOCAL_BUFFER_OFFSET[src_slot];
                        const uint32_t dst = LOCAL_BUFFER_OFFSET[dst_slot];
                        uint32_t off = 0;
                        if constexpr (a2a_full_packets > 0) {
                            noc_async_write_one_packet_set_state</*posted=*/true>(
                                dst_base, a2a_full_packet_size, /*noc=*/1, vchannel);
                            for (uint32_t pkt = 0; pkt < a2a_full_packets; ++pkt) {
                                noc_async_write_one_packet_with_state</*posted=*/true>(src + off, dst + off);
                                off += a2a_full_packet_size;
                            }
                        }
                        if constexpr (a2a_remainder_tiles > 0) {
                            noc_async_write_one_packet_set_state</*posted=*/true>(
                                dst_base, a2a_remainder_size, /*noc=*/1, vchannel);
                            noc_async_write_one_packet_with_state</*posted=*/true>(src + off, dst + off);
                        }
                        if constexpr (kPair) {
                            if (pass_n == 2) {
                                // Row B's copy of the piece, also ahead of the counter increment: the piece count
                                // per slot is unchanged.
                                const uint32_t src_b = src + pair_b_delta;
                                const uint32_t dst_b = dst + pair_b_delta;
                                uint32_t off_b = 0;
                                if constexpr (a2a_full_packets > 0) {
                                    noc_async_write_one_packet_set_state</*posted=*/true>(
                                        dst_base, a2a_full_packet_size, /*noc=*/1, vchannel);
                                    for (uint32_t pkt = 0; pkt < a2a_full_packets; ++pkt) {
                                        noc_async_write_one_packet_with_state</*posted=*/true>(
                                            src_b + off_b, dst_b + off_b);
                                        off_b += a2a_full_packet_size;
                                    }
                                }
                                if constexpr (a2a_remainder_tiles > 0) {
                                    noc_async_write_one_packet_set_state</*posted=*/true>(
                                        dst_base, a2a_remainder_size, /*noc=*/1, vchannel);
                                    noc_async_write_one_packet_with_state</*posted=*/true>(
                                        src_b + off_b, dst_b + off_b);
                                }
                            }
                        }
                        noc_semaphore_inc</*posted=*/true>(dst_sem, inc, /*noc_id=*/1, vchannel);
                    };
                const uint32_t base_f = dec_chunk * kFwd;
                const uint32_t base_b = dec_chunk * kBwd;
                mz_a = MZ_WALL();
                if (dec_chunk > 0) {
                    uint32_t v;
                    do {
                        invalidate_l1_cache();
                        v = *dec_sem_ptr;
                    } while (((v >> kShiftCdn) & kMaskC) < dec_chunk ||
                             (kBwd > 0 && ((v >> kShiftCup) & kMaskC) < dec_chunk));
                }
                // sf: next forward send (slot sf -> downstream slot sf + 1); sb: next backward send (own slot 0, then
                // slot num_cores - sb, to upstream slot num_cores - 1 - sb); tok: next slot handed to compute.
                uint32_t sf = 0, sb = 0, tok = 0;
                while (sf < kFwd || sb < kBwd || tok < num_cores) {
                    invalidate_l1_cache();
                    const uint32_t v = *dec_sem_ptr;
                    const uint32_t got_f = (v & kMaskF) - base_f;
                    const uint32_t got_b = kBwd > 0 ? ((v >> kShiftB) & kMaskB) - base_b : 0;
                    if (sf < kFwd && sf <= got_f) {
                        send(neighbor_base_addr, neighbor_semaphore_noc_addr, sf, sf + 1, 1u);
                        ++sf;
                    }
                    if (sb < kBwd && sb <= got_b) {
                        send(
                            dec_up_base_noc_addr,
                            dec_up_sem_noc_addr,
                            sb == 0 ? 0 : num_cores - sb,
                            num_cores - 1 - sb,
                            1u << kShiftB);
                        ++sb;
                    }
                    while (tok < num_cores && (tok <= kFwd ? tok <= got_f : num_cores - tok <= got_b) &&
                           cb_w2c_rdy.pages_reservable_at_back(1)) {
                        cb_w2c_rdy.reserve_back(1);
                        cb_w2c_rdy.push_back(1);
                        ++tok;
                    }
                }
                noc1_obj.async_writes_flushed<NocOptions::POSTED>();
                mz_ringw += MZ_WALL() - mz_a;
                if constexpr ((get_named_compile_time_arg_val("mz_flags") & 2u) == 0) {
                    for (uint32_t i = 1; i < Cfg::num_a2a_iters; ++i) {
                        for (uint32_t t = 0; t < num_cores; ++t) {
                            cb_w2c_rdy.reserve_back(1);
                            cb_w2c_rdy.push_back(1);
                        }
                    }
                }
            }

            // Take the data in cb_s2c_in2 and send it to the next core in the ring
            // Ring synchronization: all cores participate regardless of whether they had CB work
            for (uint32_t i = 0; i < ((mz_ag || dec_on) ? 0u : Cfg::num_a2a_iters); ++i) {
                for (uint32_t step = 0; step < num_a2a_steps_per_iter; ++step) {
                    // MZ_FLAGS bit 0 (experiment): the in2 pieces rotate around the ring ONCE per chunk (iteration 0);
                    // later W2 iterations reuse the pieces already stored in the in2 buffer (tokens only, no ring wait
                    // / send).
                    if constexpr ((get_named_compile_time_arg_val("mz_flags") & 1u) != 0) {
                        if (i > 0) {
                            if constexpr ((get_named_compile_time_arg_val("mz_flags") & 2u) == 0) {
                                cb_w2c_rdy.reserve_back(1);
                                cb_w2c_rdy.push_back(1);
                            }
                            continue;
                        }
                    }
                    if constexpr (a2a_full_packets > 0 && a2a_remainder_tiles > 0) {
                        // Resetting required as both full and partial packets exist
                        // Device 2.0 migration: legacy primitive retained: state-machine setup
                        // (noc_async_write_one_packet_set_state) has no Device 2.0 wrapper
                        noc_async_write_one_packet_set_state</*posted=*/true>(
                            neighbor_base_addr, a2a_full_packet_size, /*noc=*/1, vchannel);
                    }

                    // Wait for current data to be ready in cb_s2c_in2
                    mz_a = MZ_WALL();
                    ring_sem.wait_min(semaphore_value);
                    mz_ringw += MZ_WALL() - mz_a;

                    // Signal to compute core that data is ready
                    cb_w2c_rdy.reserve_back(1);
                    cb_w2c_rdy.push_back(1);

                    // Write tiles from local cb_s2c_in2 to neighbor's cb_s2c_in2
                    // Double buffer offset: alternate between buffer 0 and buffer 1 based on step
                    const uint32_t local_src_addr = LOCAL_BUFFER_OFFSET[step];
                    const uint64_t neighbor_dst_addr = LOCAL_BUFFER_OFFSET[(step == num_cores - 1) ? 0 : (step + 1)];

                    uint32_t pkt_offset = 0;
                    // Rely on compiler to remove loop if no full packet exists
                    for (uint32_t pkt = 0; pkt < a2a_full_packets; ++pkt) {
                        noc_async_write_one_packet_with_state</*posted=*/true>(
                            local_src_addr + pkt_offset, neighbor_dst_addr + pkt_offset);
                        pkt_offset += a2a_full_packet_size;
                    }
                    if constexpr (a2a_remainder_tiles > 0) {
                        if constexpr (a2a_full_packets > 0) {
                            // Reset here if full packets exist, otherwise, it was already set once at the top and no
                            // reset required
                            noc_async_write_one_packet_set_state</*posted=*/true>(
                                neighbor_base_addr, a2a_remainder_size, /*noc=*/1, vchannel);
                        }
                        noc_async_write_one_packet_with_state</*posted=*/true>(
                            local_src_addr + pkt_offset, neighbor_dst_addr + pkt_offset);
                    }
                    if constexpr (kPair) {
                        if (pass_n == 2) {
                            // Row B's copy of this step's piece (c_22 slot to the neighbour's c_22 slot), before the
                            // one semaphore increment of the step.
                            const uint32_t local_src_b = local_src_addr + pair_b_delta;
                            const uint32_t neighbor_dst_b = static_cast<uint32_t>(neighbor_dst_addr) + pair_b_delta;
                            uint32_t pkt_offset_b = 0;
                            if constexpr (a2a_full_packets > 0 && a2a_remainder_tiles > 0) {
                                noc_async_write_one_packet_set_state</*posted=*/true>(
                                    neighbor_base_addr, a2a_full_packet_size, /*noc=*/1, vchannel);
                            }
                            for (uint32_t pkt = 0; pkt < a2a_full_packets; ++pkt) {
                                noc_async_write_one_packet_with_state</*posted=*/true>(
                                    local_src_b + pkt_offset_b, neighbor_dst_b + pkt_offset_b);
                                pkt_offset_b += a2a_full_packet_size;
                            }
                            if constexpr (a2a_remainder_tiles > 0) {
                                if constexpr (a2a_full_packets > 0) {
                                    noc_async_write_one_packet_set_state</*posted=*/true>(
                                        neighbor_base_addr, a2a_remainder_size, /*noc=*/1, vchannel);
                                }
                                noc_async_write_one_packet_with_state</*posted=*/true>(
                                    local_src_b + pkt_offset_b, neighbor_dst_b + pkt_offset_b);
                            }
                        }
                    }

                    // Signal neighbor that data is ready (increment their semaphore value).
                    // Receiver waits via Semaphore<>::wait_min(semaphore_value); both arches
                    // advance `semaphore_value` by 1 here, just by different mechanisms.
#if defined(ARCH_BLACKHOLE)
                    // BH-safe: noc_inline_dw_write_with_state to L1 hangs on BH
                    // (dataflow_api.h:2140,2181). Use atomic-increment pattern instead;
                    // receiver-side wait condition is value-equivalent.
                    // Device 2.0 migration: legacy primitive retained: precomposed uint64_t NoC address
                    // (neighbor_semaphore_noc_addr) cannot be wrapped by Semaphore<>::inc
                    noc_semaphore_inc</*posted=*/true>(neighbor_semaphore_noc_addr, /*incr=*/1, /*noc_id=*/1, vchannel);
                    ++semaphore_value;
#else
                    // WH: original stateful path.
                    // Device 2.0 migration: legacy primitive retained: paired with
                    // noc_inline_dw_write_set_state above
                    noc_inline_dw_write_with_state<
                        /*update_addr_lo=*/false,
                        /*update_counter=*/true,
                        /*posted=*/true,
                        /*update_addr_hi=*/false,
                        /*update_val=*/true>(++semaphore_value);
#endif

                    // Ensure writes have left the core before continuing
                    noc1_obj.async_writes_flushed<NocOptions::POSTED>();
                }
            }

            MZ_TS("D1_RING", mz_ringw);
            mz_a = MZ_WALL();
            cb_c2s_out.wait_front(num_w0_w1_tiles_h);
            if constexpr (kPair) {
                if (pass_n == 2) {
                    // Both chunks' pages: the 64 rows start at the first chunk's half.
                    cb_c2s_out.wait_front(2 * num_w0_w1_tiles_h);
                }
            }
            MZ_TS("D1_OUT", MZ_WALL() - mz_a);
            if (dec_on) {
                // Compute has packed this chunk's W2 output, so it no longer reads the in2 slots: credit the
                // neighbours that write them.
                if (mz_jump) {
                    if (++dec_chunk < dec_total_chunks) {
                        for (uint32_t d = 0; d < kJ; ++d) {
                            noc_semaphore_inc</*posted=*/true>(
                                jump_up_sem[d], 1u << kJCreditShift, /*noc_id=*/1, vchannel);
                        }
                    }
                } else if (++dec_chunk < dec_total_chunks) {
                    noc_semaphore_inc</*posted=*/true>(dec_up_sem_noc_addr, 1u << kShiftCdn, /*noc_id=*/1, vchannel);
                    if constexpr (kBwd > 0) {
                        noc_semaphore_inc</*posted=*/true>(
                            neighbor_semaphore_noc_addr, 1u << kShiftCup, /*noc_id=*/1, vchannel);
                    }
                    noc1_obj.async_writes_flushed<NocOptions::POSTED>();
                }
            }

            const uint32_t source_base_l1_addr = cb_c2s_out.get_read_ptr();
            [[maybe_unused]] const uint32_t elts_per_page = source_width_tiles * tile_width;

            if constexpr (local_output) {
                // Final output rows: row bt of this chunk belongs to token (t, k) of the expert's e_t
                // page; this core's slice of it lands in page k * T + t of [k, T, H] at the core's
                // column offset. Non-posted writes; the flush before pop_front below frees the source.
                if (output_width_tiles_core > 0) {
                    noc_async_read_barrier(/*noc=*/1);
                    volatile tt_l1_ptr uint32_t* map =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_output_map_addr);
                    const auto output_accessor = TensorAccessor(LoArgs::out_args, local_output_addr);
                    for (uint32_t bt = 0; bt < num_tokens_block; ++bt) {
                        const uint32_t token_id = map[bt * e_t_entry_words];
                        const uint32_t k_slot = map[bt * e_t_entry_words + 1];
                        const uint64_t dst_noc_addr = output_accessor.get_noc_addr(
                            k_slot * total_tokens + token_id, local_output_col_offset_bytes, /*noc=*/1);
                        noc_async_write(
                            source_base_l1_addr + bt * source_width_tiles * tile_width_size_bytes,
                            dst_noc_addr,
                            local_output_row_bytes,
                            /*noc=*/1);
                    }
                }
            } else {
                // Staging ring rows for the fused combine (or the kernel-less combine cores' L1 in
                // compute_only).
                uint32_t width_tiles_to_send = output_width_tiles_core;  // split width of hidden dim, maybe padded
                uint32_t width_tiles_sent = 0;

                while (width_tiles_to_send > 0) {
                    const uint32_t width_tile_start = width_tile_base + width_tiles_sent;
                    const uint32_t dest_width_shard = width_tile_start / combine_shard_width_tiles;
                    const uint32_t dest_width_offset_tiles = width_tile_start % combine_shard_width_tiles;

                    const uint32_t dest_width_offset_bytes = dest_width_offset_tiles * tile_width_size_bytes;

                    const uint32_t width_transfer_tiles = std::min(
                        combine_shard_width_tiles - dest_width_offset_tiles,
                        output_width_tiles_core - width_tiles_sent);
                    const uint32_t width_transfer_bytes = width_transfer_tiles * tile_width_size_bytes;

                    // In production: at each expert's first chunk, wait for combine to signal that the
                    // buffer segment is available. The wait also acts as an implicit barrier between
                    // experts -- `noc_async_write_one_packet_set_state` sets a global size state for
                    // subsequent posted writes, and consecutive experts may use different
                    // `width_transfer_bytes`. Without the inter-expert barrier, queued writes from a
                    // prior expert could be issued with the next expert's state.
                    // In compute_only there's no consumer to wait for, so we explicitly flush previous
                    // chunk's writes before reissuing set_state for this chunk.
                    if constexpr (compute_only) {
                        noc1_obj.async_writes_flushed();  // non-posted in compute_only; use NON-posted flush API
                    } else if (chunk == 0) {
                        combine_sem.wait(combine_semaphore_val);
                    }

                    uint32_t dest_height_shard = dest_height_shard_start;
                    uint32_t shard_row = shard_row_start;
                    for (uint32_t bt = 0; bt < num_tokens_block; ++bt) {
                        const uint32_t shard_row_offset_bytes =
                            shard_row * combine_shard_width_tiles * tile_width_size_bytes;

                        const auto dest_noc_x =
                            output_shard_core_map[2 * (dest_height_shard * width_shard_dim + dest_width_shard)];
                        const auto dest_noc_y =
                            output_shard_core_map[2 * (dest_height_shard * width_shard_dim + dest_width_shard) + 1];

                        // Device 2.0 migration: legacy primitive retained: precomposed uint64_t NoC address
                        // used as state-machine base
                        const uint64_t dest_noc_addr_base =
                            get_noc_addr(dest_noc_x, dest_noc_y, output_base_l1_addr, 1);
                        // Device 2.0 migration: legacy primitive retained: state-machine setup
                        // (noc_async_write_one_packet_set_state) has no Device 2.0 wrapper
                        noc_async_write_one_packet_set_state</*posted=*/kPostedWrite>(
                            dest_noc_addr_base, width_transfer_bytes, /*noc=*/1, vchannel);

                        const uint32_t dest_l1_addr = output_base_l1_addr + output_buffer_offset_bytes +
                                                      dest_width_offset_bytes + shard_row_offset_bytes;

                        const uint32_t source_l1_addr =
                            source_base_l1_addr + (bt * source_width_tiles + width_tiles_sent) * tile_width_size_bytes;

                        // Device 2.0 migration: legacy primitive retained: paired with
                        // noc_async_write_one_packet_set_state above
                        noc_async_write_one_packet_with_state</*posted=*/kPostedWrite>(source_l1_addr, dest_l1_addr);

                        if (++shard_row == ((dest_height_shard < tokens_per_height_shard_rem)
                                                ? tokens_per_height_shard_chunk + 1
                                                : tokens_per_height_shard_chunk)) {
                            ++dest_height_shard;
                            shard_row = 0;
                        }
                    }
                    width_tiles_sent += width_transfer_tiles;
                    width_tiles_to_send -= width_transfer_tiles;

                    if (width_tiles_to_send == 0) {
                        dest_height_shard_start = dest_height_shard;
                        shard_row_start = shard_row;
                    }
                }
            }  // staging ring rows

            // Source CB recycle barrier: must wait for NIU to finish READING source L1 before
            // cb_pop_front recycles those pages. compute_only and local_output use non-posted
            // writes (kPostedWrite=false), so the posted-write counter is 0 -> posted-flush is a
            // no-op and cb_pop_front would race with in-flight reads -> source clobber.
            if constexpr (!has_combine) {
                noc1_obj.async_writes_flushed();  // non-posted: flush issuer queue for non-posted writes
            } else {
                noc1_obj.async_writes_flushed<NocOptions::POSTED>();  // production: original posted flush
            }
            cb_c2s_out.pop_front(num_w0_w1_tiles_h);
            if constexpr (kPair) {
                if (pass_n == 2) {
                    // Second chunk's pages, in a pop of its own: a dataflow pop wraps only when it ends exactly at
                    // the end of the CB.
                    cb_c2s_out.pop_front(num_w0_w1_tiles_h);
                }
            }

            // Signal to tilize cores that they can send another chunk of tiles
            // Device 2.0 migration: legacy primitive retained: precomposed uint64_t NoC address
            // (matmul_chunk_available_semaphore_noc_addr) cannot be wrapped by Semaphore<>::inc
            if constexpr (kPair) {
                // The tilize side counts chunks: release every chunk of the pass.
                noc_semaphore_inc</*posted=*/true>(
                    matmul_chunk_available_semaphore_noc_addr, /*incr=*/pass_n, /*noc_id=*/1, /*vc=*/vchannel);
            } else {
                noc_semaphore_inc</*posted=*/true>(
                    matmul_chunk_available_semaphore_noc_addr, /*incr=*/1, /*noc_id=*/1, /*vc=*/vchannel);
            }
            MZ_TS("D1_END", 0);
            if constexpr (kPair) {
                chunk += pass_n - 1;  // the loop's ++chunk then moves past the whole pass
            }
        }
        if constexpr (has_combine) {
            combine_semaphore_inc();
            // Every combine core we signalled releases us once per expert.
            combine_semaphore_val += height_shard_dim * num_combine_cols;
        }
        // (compute_only branch: nothing to do -- the next expert's first chunk flushes any
        //  in-flight writes via the inter-chunk flush before its set_state. Output buffer
        //  toggle below picks the other half so there's no destination overlap either.
        //  local_output: every chunk's writes were flushed before pop_front; the commit of the
        //  output is waited for once at the end.)
        output_buffer_idx = !output_buffer_idx;
    }

    if constexpr (!has_combine) {
        // Non-posted writes need the ACK barrier (not just the issuer-queue flush) so the
        // destination (compute_only: the matmul output L1; local_output: the final output tensor)
        // is committed before the host or the next op reads it.
        noc1_obj.async_full_barrier();
    } else {
        // wait for combine to do its final semaphore increment before resetting. Otherwise, leads to hang.
        combine_sem.wait(combine_semaphore_val);
        combine_sem.set(0);
        noc1_obj.async_writes_flushed<NocOptions::POSTED>();
        // Atomics expect an ack on Blackhole (posted is forced off) and the next kernel snapshots the NIU ack counter
        // at its start: wait for the ack here.
        noc1_obj.async_atomic_barrier();
    }
}
