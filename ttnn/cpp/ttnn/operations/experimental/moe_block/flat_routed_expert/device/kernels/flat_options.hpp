// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The flat routed expert's compile-time options, as the kernels see them.
//
// The host (flat_routed_expert_program_factory.cpp, flat_option_args) gives every flat-expert kernel the same named
// compile-time args, one per option below; an option a configuration does not use is 0. The kernels read them here
// once, as constexpr values, and pick code paths with `if constexpr` - no preprocessor defines. A value only one kernel
// (or one kind of core) uses is that kernel's own named compile-time arg, read in the kernel (the kernel's header
// comment lists them). The only positional compile-time args are the DRAM tensors' accessor args (flat_accessors.hpp:
// a TensorAccessorArgs chain is offset-based), which every data-movement kernel carries from index 0.
#pragma once

#include <cstdint>

#include "api/compile_time_args.h"

namespace flat_options {

// ---- the dynamic schedule (expert_schedule.hpp), the same in every kernel so every core builds the same schedule ----
// local experts a schedule can hold (16, 32 or 64: sizes its arrays)
constexpr uint32_t max_experts = get_named_compile_time_arg_val("max_experts");
// token rows per sub-block (row tiles per sub-block x 32)
constexpr uint32_t rows_per_sub_block = get_named_compile_time_arg_val("rows_per_sub_block");
// gate/up weight ring regions: how many experts' gate/up weights the ring holds at once
constexpr uint32_t gate_up_ring_regions = get_named_compile_time_arg_val("gate_up_ring_regions");
// column passes of this many 16-column units in a half-sync DST (gate_up_compute.cpp); 0: one pass
constexpr uint32_t gate_up_col_pass_units = get_named_compile_time_arg_val("gate_up_col_pass_units");
// Minimum sub-blocks per pinned chunk. Zero disables pinning (expert_schedule.hpp).
constexpr uint32_t pin_chunk_sub_blocks = get_named_compile_time_arg_val("pin_chunk_sub_blocks");
// Base ratio of the longest run to the others' mean. Long runs with resident down weights use half this ratio.
constexpr uint32_t pin_min_ratio = get_named_compile_time_arg_val("pin_min_ratio");
// with pinning, the down weights are read once per gate/up load into that load's ring region (as the gate/up weights)
// instead of once per schedule entry
constexpr bool down_weights_per_load = get_named_compile_time_arg_val("down_weights_per_load") != 0;
// bytes of CB 7 scratch a RISC reads the schedule's DRAM rows into (each RISC owns two of them)
constexpr uint32_t schedule_scratch_bytes = get_named_compile_time_arg_val("schedule_scratch_bytes");
constexpr uint32_t is_schedule_leader = get_named_compile_time_arg_val("is_schedule_leader");
constexpr uint32_t schedule_leader_xy = get_named_compile_time_arg_val("schedule_leader_xy");
constexpr uint32_t schedule_ready_sem = get_named_compile_time_arg_val("schedule_ready_sem");
// bytes of the schedule page a data-movement kernel hands its compute kernel (CB 6, schedule_meta.hpp)
constexpr uint32_t schedule_page_bytes = get_named_compile_time_arg_val("schedule_page_bytes");

// ---- the problem's shape, the same in every kernel ----
// local experts of a chip (the schedule's max_experts is the capacity above it)
constexpr uint32_t local_experts = get_named_compile_time_arg_val("local_experts");
// row tiles of a sub-block (the token rows of a sub-block, in tiles: rows_per_sub_block / 32)
constexpr uint32_t row_tiles_per_sub_block = rows_per_sub_block / 32;
// hidden size and intermediate size, in tiles
constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t intermediate_tiles = get_named_compile_time_arg_val("intermediate_tiles");
// bytes of an x tile (after the tilize) and of an h tile (after gate/up)
constexpr uint32_t x_tile_bytes = get_named_compile_time_arg_val("x_tile_bytes");
constexpr uint32_t h_tile_bytes = get_named_compile_time_arg_val("h_tile_bytes");

// ---- x ----
// K tiles of an x super-block (a row-major chunk of x is super_block_tiles x 32 columns)
constexpr uint32_t super_block_tiles = get_named_compile_time_arg_val("super_block_tiles");
// The combined expert reads BFP8 rows from dispatch. Standalone inputs are BF16.
constexpr bool x_packed = get_named_compile_time_arg_val("x_packed") != 0;
// x is read through a token index (x row token_index[r] for flat row r) instead of row by row
constexpr bool x_indexed = get_named_compile_time_arg_val("x_indexed") != 0;
// super-blocks of a sub-block (a sub-block's K tiles are that many super_block_tiles)
constexpr uint32_t super_blocks_per_sub_block = get_named_compile_time_arg_val("super_blocks_per_sub_block");
// K tiles of an x block (a gate/up weight block's, too): the x blocks of a sub-block are hidden_tiles / x_block_k_tiles
constexpr uint32_t x_block_k_tiles = get_named_compile_time_arg_val("x_block_k_tiles");
// x pieces a gate/up core's x block arrives in (the x arrival semaphore counts pieces)
constexpr uint32_t x_chain_pieces = get_named_compile_time_arg_val("x_chain_pieces");
// unicast VC of the x writes (the feeders' into the snake heads, the snake's forwarding): their own
constexpr uint32_t x_vc = get_named_compile_time_arg_val("x_vc");
constexpr uint32_t rs_vc = get_named_compile_time_arg_val("rs_vc");
constexpr uint32_t h_link_depth = get_named_compile_time_arg_val("h_link_depth");
// semaphore: the pieces of x that arrived in a gate/up core's x ring (on the head from the feeders, else from the
// predecessor); and the count of x blocks the core's successor freed (the forwarder's, on the predecessor)
constexpr uint32_t x_arrived_sem = get_named_compile_time_arg_val("x_arrived_sem");
constexpr uint32_t x_slot_free_sem = get_named_compile_time_arg_val("x_slot_free_sem");
// Direct feeders post arrivals separately. Each head returns credits to all feeders.
constexpr uint32_t x_feeder0_xy = get_named_compile_time_arg_val("x_feeder0_xy");
constexpr uint32_t x_feeder1_xy = get_named_compile_time_arg_val("x_feeder1_xy");
constexpr uint32_t x_feeder2_xy = get_named_compile_time_arg_val("x_feeder2_xy");
constexpr uint32_t x_feeder3_xy = get_named_compile_time_arg_val("x_feeder3_xy");
constexpr uint32_t x_feeder0_arr_sem = get_named_compile_time_arg_val("x_feeder0_arr_sem");
constexpr uint32_t x_feeder1_arr_sem = get_named_compile_time_arg_val("x_feeder1_arr_sem");
constexpr uint32_t x_feeder2_arr_sem = get_named_compile_time_arg_val("x_feeder2_arr_sem");
constexpr uint32_t x_feeder3_arr_sem = get_named_compile_time_arg_val("x_feeder3_arr_sem");
constexpr uint32_t x_head0_freed_sem = get_named_compile_time_arg_val("x_head0_freed_sem");
constexpr uint32_t x_head1_freed_sem = get_named_compile_time_arg_val("x_head1_freed_sem");
// gate/up cores: the semaphores the x receiver publishes its consumed-block count and its end count in, for the x
// forwarder on the other RISC
constexpr uint32_t x_consumed_sem = get_named_compile_time_arg_val("x_consumed_sem");
constexpr uint32_t x_end_sem = get_named_compile_time_arg_val("x_end_sem");

// ---- gate/up weights (gate_up_weight_read.hpp) ----
// tiles of a gate/up weight block, and the weight ring's blocks (0: one load, gate_up_blocks_per_expert)
constexpr uint32_t gate_up_block_tiles = get_named_compile_time_arg_val("gate_up_block_tiles");
constexpr uint32_t gate_up_weight_ring_blocks = get_named_compile_time_arg_val("gate_up_weight_ring_blocks");
constexpr uint32_t gate_up_block_bytes = get_named_compile_time_arg_val("gate_up_block_bytes");
constexpr uint32_t gate_up_blocks_per_expert = get_named_compile_time_arg_val("gate_up_blocks_per_expert");
constexpr uint32_t gate_up_reads_in_flight = get_named_compile_time_arg_val("gate_up_reads_in_flight");
constexpr uint32_t gate_up_read_pieces = get_named_compile_time_arg_val("gate_up_read_pieces");
// the receiver hands the weight reader its loads list through this semaphore (a mailbox word)
constexpr uint32_t gate_up_mailbox_sem = get_named_compile_time_arg_val("gate_up_mailbox_sem");
// the receiver's count of landing slots granted to the weight reads, and the reads' count of landed blocks
constexpr uint32_t gate_up_grant_sem = get_named_compile_time_arg_val("gate_up_grant_sem");
constexpr uint32_t gate_up_data_sem = get_named_compile_time_arg_val("gate_up_data_sem");

// ---- gate/up compute and the h exchange ----
// gate/up cores (every one writes a slice of h to the down chain heads), and the gate/up tile pairs of a core
constexpr uint32_t gate_up_core_count = get_named_compile_time_arg_val("gate_up_core_count");
constexpr uint32_t gate_up_tile_pairs = get_named_compile_time_arg_val("gate_up_tile_pairs");
// the h buffers of a down core (h(v) lives in buffer v % h_buffers) and the semaphores counting the gate/up slices that
// arrived in buffers 0, 1 and 2 (one shared count could be completed by a fast core's next slice)
constexpr uint32_t h_buffers = get_named_compile_time_arg_val("h_buffers");
constexpr uint32_t h_gather_sem_0 = get_named_compile_time_arg_val("h_gather_sem_0");
constexpr uint32_t h_gather_sem_1 = get_named_compile_time_arg_val("h_gather_sem_1");
constexpr uint32_t h_gather_sem_2 = get_named_compile_time_arg_val("h_gather_sem_2");
// LAB: h buffers 3..5 (FLAT_HBUF up to 6; ids free on the down cores)
constexpr uint32_t h_gather_sem_3 = get_named_compile_time_arg_val("h_gather_sem_3");
constexpr uint32_t h_gather_sem_4 = get_named_compile_time_arg_val("h_gather_sem_4");
constexpr uint32_t h_gather_sem_5 = get_named_compile_time_arg_val("h_gather_sem_5");
// a gate/up core's go semaphore (the down cores' coordinator releases the next h with it)
constexpr uint32_t go_sem = get_named_compile_time_arg_val("go_sem");
// gate/up weights interleaved at 16 columns (half tiles) instead of 32: the activation works on faces (glu_faces.hpp)
constexpr bool half_width_gate_up = get_named_compile_time_arg_val("half_width_gate_up") != 0;
// LAB: non-gated experts, h = relu(x Wu)^2 (gate_up_tile_pairs is then the up tiles of a core)
constexpr bool nongated = get_named_compile_time_arg_val("nongated") != 0;
// LAB: wait-time accounting (lab_prof.hpp)
constexpr bool lab_prof = get_named_compile_time_arg_val("lab_prof") != 0;
// LAB down K-split: team size k (1: off), a down core's owned output columns, its team's columns, the gate/up slices of
// one h buffer (gate/up cores per K slice), and the reduce-scatter semaphores (partials arrived / landing freed)
constexpr uint32_t down_ksplit = get_named_compile_time_arg_val("down_ksplit");
constexpr uint32_t down_out_columns = get_named_compile_time_arg_val("down_out_columns");
constexpr uint32_t down_team_columns = get_named_compile_time_arg_val("down_team_columns");
constexpr uint32_t down_out_offset = get_named_compile_time_arg_val("down_out_offset");  // (the owned columns' place in the team's)
constexpr uint32_t h_gather_slices = get_named_compile_time_arg_val("h_gather_slices");
constexpr uint32_t reduce_arrived_sem = get_named_compile_time_arg_val("reduce_arrived_sem");
constexpr uint32_t reduce_arrived_sem1 = get_named_compile_time_arg_val("reduce_arrived_sem1");
constexpr uint32_t reduce_arrived_sem2 = get_named_compile_time_arg_val("reduce_arrived_sem2");
constexpr uint32_t reduce_depth = get_named_compile_time_arg_val("reduce_depth");
constexpr uint32_t partial_tile_bytes = get_named_compile_time_arg_val("partial_tile_bytes");  // (LAB)
constexpr uint32_t reduce_free_sem1 = get_named_compile_time_arg_val("reduce_free_sem1");
constexpr uint32_t reduce_free_sem2 = get_named_compile_time_arg_val("reduce_free_sem2");
constexpr uint32_t reduce_free_sem = get_named_compile_time_arg_val("reduce_free_sem");
// LAB timing switches (FLAT_LAB_FLAGS): 1 no reduce-scatter traffic (local partials only, wrong y)
constexpr uint32_t lab_flags = get_named_compile_time_arg_val("lab_flags");
constexpr uint32_t rs_arg_base = get_named_compile_time_arg_val("rs_arg_base");  // (LAB K-split)
constexpr bool down_rs_owner = get_named_compile_time_arg_val("down_rs_owner") != 0;  // (owns columns, writes y)
constexpr uint32_t down_rs_owners = get_named_compile_time_arg_val("down_rs_owners");  // (owners a team)
// 16-column units a gate/up core computes per row (0: whole gate/up tile pairs, 2 x NP tiles a row)
constexpr uint32_t gate_up_units = get_named_compile_time_arg_val("gate_up_units");
// h tiles a gate/up core produces per row with 16-column units
constexpr uint32_t gate_up_units_h_tiles = get_named_compile_time_arg_val("gate_up_units_h_tiles");
// row passes: row tiles a pass when DEST holds fewer than a whole sub-block's gate/up tiles (0: one pass)
constexpr uint32_t row_tiles_per_pass = get_named_compile_time_arg_val("row_tiles_per_pass");
// row tiles of an x block (the x path's unit): a row pass's with row passes (each pass waits for, and frees, its own
// x blocks), else a sub-block's
constexpr uint32_t x_row_tiles = get_named_compile_time_arg_val("x_row_tiles");
constexpr uint32_t x_rows_per_sub_block = x_row_tiles * 32;
// x blocks (of x_row_tiles row tiles) the gate/up core's x ring holds (the plan's x_ring_blocks counts blocks of a
// sub-block's row tiles: x_ring_xblocks is that x row_tiles_per_sub_block / x_row_tiles)
constexpr uint32_t x_ring_xblocks = get_named_compile_time_arg_val("x_ring_xblocks");

// ---- down and y ----
// down cores
constexpr uint32_t down_core_count = get_named_compile_time_arg_val("down_core_count");
// semaphores of a down core: h pieces that arrived from the predecessor, the h freed (reported to the predecessor), and
// the coordinator's count of the done reports
constexpr uint32_t h_arrived_sem = get_named_compile_time_arg_val("h_arrived_sem");
constexpr uint32_t h_slot_free_sem = get_named_compile_time_arg_val("h_slot_free_sem");
constexpr uint32_t down_done_sem = get_named_compile_time_arg_val("down_done_sem");
// y tile columns of a down core, K tiles of a down weight block and the block's tiles, blocks an expert's down weights
// take: the values of the down core's column width (one kernel set a width; 0 on the other kernels)
constexpr uint32_t down_columns = get_named_compile_time_arg_val("down_columns");
constexpr uint32_t down_k_block_tiles = get_named_compile_time_arg_val("down_k_block_tiles");
constexpr uint32_t down_block_tiles = get_named_compile_time_arg_val("down_block_tiles");
// (the divisor is never a literal 0, even in the branch the 0 skips: GCC's -Wdiv-by-zero sees through the ternary)
constexpr uint32_t down_blocks_per_expert =
    down_k_block_tiles ? intermediate_tiles / (down_k_block_tiles ? down_k_block_tiles : 1u) : 0;
// y is written row major (bf16 rows), not as bfp8 tiles: the down compute pack-untilizes, and down_weight_reader
// (NCRISC, NoC 0) writes the rows (y_row_major.hpp) - not down_core_writer (BRISC), whose NoC 1 carries the h chain
constexpr bool y_row_major = get_named_compile_time_arg_val("y_row_major") != 0;
// row tiles of y in flight per down core (the row-major out CB's capacity)
constexpr uint32_t y_row_major_rows = get_named_compile_time_arg_val("y_row_major_rows");
// DRAM banks the down weight blocks are spread over (block k of a core in the bank of its pattern's entry k % banks)
constexpr uint32_t down_weight_banks = get_named_compile_time_arg_val("down_weight_banks");
// the down weight ring's capacity in blocks
constexpr uint32_t down_weight_ring_blocks = get_named_compile_time_arg_val("down_weight_ring_blocks");

// ---- running together with the combine (routed_experts_combine) ----
// The y writers' (down_weight_reader) per-core runtime-arg indices of their combine args, 0 on other kernels and when
// the op does not run with the combine: the writer index, the progress reports to the combine (combine_done.hpp),
// the L1 hand-off of y rows (y_row_major.hpp; 0 when the combine takes y from DRAM)
constexpr uint32_t combine_writer_index_arg = get_named_compile_time_arg_val("combine_writer_index_arg");
constexpr uint32_t combine_report_arg = get_named_compile_time_arg_val("combine_report_arg");
constexpr uint32_t combine_handoff_arg = get_named_compile_time_arg_val("combine_handoff_arg");
constexpr bool reports_to_combine = combine_report_arg != 0;
constexpr bool hands_y_to_combine = combine_handoff_arg != 0;

}  // namespace flat_options
