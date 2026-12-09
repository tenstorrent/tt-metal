# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_mm — program descriptor (op_design.md → Blocking Model).

Output 2-D block split: the output tile grid (batch folded into M while B is shared) is cut into
`bm x bn` blocks, spread over the whole compute grid with `split_work_to_cores(row_wise=True)`.
Each block runs one pipeline pass over its whole K range:

    load_block_operands      reader  (NCRISC, NoC0): A / B K-windows of `k_chunk_tiles` from DRAM; when
                             K % 32 != 0 the last window's K padding is zeroed in L1 (once per block). With
                             transpose_a the A window carries the STORED tiles (page k*Mt + m per image).
    bf16_out2d_dram:
      transpose_a_window       compute (transpose_a only): matmul_block PreKBlockFn — the stored A window
                               (cb_a_stored) transposed tile by tile in place into its alias cb_a_chunk
      matmul_accumulate_block  compute: matmul_block, fp32 partial packer-L1-accumulated in cb_partial_acc
      downcast_block           compute: copy fp32 partial -> a.dtype output block (the single rounding)
    fp32_sfpu_rank1:
      sfpu_fp32_matmul_block   compute: SFPU rank-1 updates, bm x bn fp32 accumulators resident in DEST for the
                               whole K range, packed straight into the Float32 output block (transpose_a: the
                               math RISC reads A elements from the stored tile with swapped address arithmetic)
    deliver_a_panel          writer  (BRISC, NoC1), A multicast only: the block-row's injector reads the A K-panel
                             once and multicasts it into cb_a_chunk of the block-row's cores in S slices, each pushed
                             per K window as it lands (the reader then streams B only); bf16 transpose_a: the
                             injector's compute transposes each slice once before its send (transpose_a_slice)
    store_block              writer  (BRISC, NoC1): bm rows of bn tiles to DRAM, ragged edges skipped

The two regimes share the reader, the writer, the work split and the K streaming; only the compute kernel, its
block-size bound and the CB formats differ.

A delivery (regime bf16_out2d_mcast, Refinement 3; the float32 engine shares the reader / writer and so the
delivery): A does not vary with n, so the cores whose blocks share (batch_group, m_block) need the same A. When every
core owns one block, a block-row spans more than one block, the A K-panel fits A_PANEL_BYTES_MAX and the A re-reads
removed clear A_MCAST_MIN_SAVED_BYTES (`a_mcast_applies`), each block-row's cores form one multicast group (NoC1, the
writer's) and cb_a_chunk holds the whole A K-panel (single-use slots): the group's first core (the injector) reads the
panel from DRAM once and multicasts it into the others' slots, with no readiness handshake (nothing is overwritten), so
no core waits on another core's progress. A then crosses DRAM once per block-row instead of once per block, and the
block-size key prices it that way. The panel travels in S slices of whole K windows (`a_mcast_slices`: at most
A_MCAST_SLICES_MAX, each at least A_MCAST_SLICE_BYTES_MIN), one Flag ttnn.Mcast channel per slice (semaphores
0 .. S-1): the injector issues every slice's DRAM reads up front and sends slice s as soon as it landed, and every core
pushes a slice's windows as soon as it has it, so compute starts on the first slice instead of after the whole panel.
bfloat16 transpose_a: the injector's compute transposes each landed slice in place (cb_a_stored alias, token back on
cb_a_token) before its send, so every core receives LOGICAL tiles and only cores without the multicast transpose per
window.

2D multicast (regime bf16_out2d_mcast2d, Refinement 7b): B does not vary with m either, so the cores whose blocks share
n_block need the same B. When every core owns one block and the block grid fits the core grid (`mcast_2d_orientation`:
num_blocks_n x num_blocks_m on (x, y), or transposed), block (m, n) runs on core (n, m) (or (m, n)) of that sub-grid, so a
block-row and a block-column are each ONE multicast rectangle (a row or a column of the sub-grid), and A and B each
cross DRAM once (`mcast_2d_applies` prices both that way in the block-size key). Both K-panels are resident whole-K (one
K window: cb_a_chunk = bm x K, cb_b_chunk = K x bn, single-use slots):
    deliver_b_panel   reader (NoC0): the block-column's injector (its m_block (n + num_blocks_m / 2) % num_blocks_m core,
                      MCAST_2D_DIAGONAL / MCAST_2D_B_SHIFT) reads the B panel once and multicasts it (one Flag channel).
    read_a_panel      reader (NoC0), the block-row's A injector (its n_block m % num_blocks_n core: the injectors sit on
                      the sub-grid's diagonal): the A panel's DRAM reads, A_READ_AHEAD_SLICES_2D slices ahead, in row
                      slices of whole subblock rows (APanel, at most A_MCAST_2D_SLICES_MAX); one cb_a_landed token per
                      landed slice to the writer (A_READ_ON_READER: NoC1 DRAM reads ran ~200 GB/s aggregate). Compute-
                      bound blocks (`block_compute_ns` > the panel's delivery) issue them once the core's B has landed.
    deliver_a_panel   writer (NoC1): multicasts each landed slice along the block-row (one Flag channel per slice).
    panel_rows_block  compute: per A slice, its rows x bn with the whole K in DEST (matmul_block, one K block), rounded
                      straight into cb_out_block (with a bias: an fp32 row chunk + add_bias_bcast_rows), so compute
                      starts on the first rows instead of after the panel and no fp32 block accumulator exists (the
                      block may exceed C5, up to OUT_BLOCK_2D_TILES_MAX within MCAST_2D_L1_BYTES_MAX).
    store_block       writer: after the panel's delivery (an earlier drain, EARLY_STORE_DRAIN, competes with it).
Semaphores: the A channels 0 .. S_a - 1, the B channel S_a (no split-K gather on this map).

Streamed 2D maps (Refinement 7c): the same block -> core map when the whole-K panels do not fit L1, so a slot is
rewritten and every A / B channel is a ring slot with a readiness handshake (a receiver acks its free slot; the
injector's send waits for every ack and returns once its source was read out); all of it on the reader (NoC0), the
writer only stores. `mcast_2d_fits` takes the resident map first, then:
    streamed rows (bf16_out2d_mcast2d_stream, `mcast_2d_stream_plan`): B's whole-K panel stays resident (deliver_b_panel)
                      and A streams along the block-row in row slices of whole K through a_stream_depth slots
                      (stream_a_rows: the injector reads slice i into slot i % depth and sends it on channel i % depth);
                      compute is panel_rows_block over the slices, the output a row ring the writer drains. No block
                      cap: a core's rows are an M stream (the core's "M blocks"), B reused across them.
    K-streamed panels (bf16_out2d_mcast2d_kstream, `mcast_2d_kstream_plan`): not even B's panel fits (long K), so both
                      operands travel in K windows (A's bm x kw along the block-row, B's kw x bn along the block-column,
                      rings of a_stream_depth / b_stream_depth slots: stream_k_windows) and compute is the 1D path's
                      matmul_accumulate_block + downcast_block (fp32 partial, block within C5). On wide N a core runs S
                      consecutive blocks of its block-row (the core grid is num_blocks_m x num_blocks_n / S), A re-streamed
                      for each; the blocking key prices A's S crossings and the S waves.
Semaphores: A's ring channels from 0, two each (data-ready, consumer-ready), then B's channels (the resident panel's
one each, the ring's two each).

B NoC balance (bf16_wide_n_noc_balance): a core's B stream is split over both NoCs — tile (k, c) of a window on NoC1
iff (k + c + phase) % B_NOC1_PERIOD == 0 (phase = the core's rank), interleaved with the NoC0 reads in issue order, one
read barrier per NoC per window. With the A multicast the NoC1 share opens only once the core's whole A panel has
landed (until then the NoC1-assigned tiles go out after the NoC0 share drains), so B never slows the panel's slice
sends on NoC1 — and on the injector its own NoC1 A reads have all retired by then (the two RISCs share NoC1's read
command buffer and response counter). Cores whose B stream is under B_NOC1_MIN_TILES keep every read on NoC0.

Split-K (regime bf16_splitk_combine, Refinement 5; bfloat16 only): when the output tiles fill at most half the grid
(`splitk_applies`), each block's dependent K axis is split over Gk cores (`choose_k_split`): one (block, K slice) unit
per core, ordered (block-row, K slice, n_block) with n fastest so the A multicast groups still share their A. Every
slice but the last (shortest) is a peer: its compute stops after matmul_accumulate_block and its writer
(`send_partial`) writes the fp32 partial into the root's cb_partial_gather and increments the root's semaphore. The
root's reader (`gather_partials`) waits for Gk - 1 increments, its compute (`combine_block`) packer-L1-accumulates
the gathered partials onto its own fp32 partial, then downcasts and stores as usual. Per-core K ranges and window
counts are runtime args.

Split-K on the float32 engine (fp32_split_k): the fp32 engine is SFPU-compute-bound, so an output that under-fills the
grid leaves most cores idle. The blocking and the K split are chosen jointly by one cost model (`choose_fp32_plan`):
the unsplit pick (Gk = 1) unless a (block, Gk, combine-tree fan-in) is modelled FP32_SPLIT_MIN_GAIN x faster. A block's
Gk slices combine along a tree (`combine_tree`; fan-in = Gk is the flat combine): every node packs its fp32 sum into
cb_out_block as an unsplit core packs its output, a node with children first folds their gathered partials onto it
(packer L1 accumulation, as the bf16 root's combine_block), and its writer either stores the block (the tree's root)
or sends it into its parent's cb_partial_gather (send_partial). Split shapes stream K in 1-tile windows
(FP32_SPLIT_K_CHUNK_TILES_MAX).

Valid rows (float32 engine): the SFPU sweeps only the valid rows of each A tile (M % 32 on an image's last M tile, 0 on
a ragged block's tile past the tensor), so its cost scales with the valid rows; the cost model prices blocks that way
(`fp32_tile_us`).

Row slabs on the float32 engine (fp32_row_split): when the plan's whole-K-tile units leave cores idle and K is short
(the B staging per K tile is small next to the row sweep), each bm x bn block is cut into S slabs of consecutive padded
rows, at most 32 each, one slab per core (`choose_fp32_row_split`, priced against choose_fp32_plan's pick with both
plans' pipeline fill). Output rows are independent: no combine, and every row is summed in the engine's own order. A
slab's rows fold mod 32 into ONE 1 x bn accumulator set (a slab straddling two A tiles of the block uses disjoint row
slots), so B is staged once per K tile and the 1 x bn quad / pair / single kernels (and their splat words) sweep
[row_lo, row_hi) of each A tile it touches; the reader loads only those A tiles; the writer stores each output tile's
slab rows as face-row runs of the packed tile (at most three NoC writes per tile). Every padded row of a block belongs
to exactly one slab (padding rows are written as zeros, as unsplit). Slab cores re-read their block's B panel, so their
B stream always takes the NoC1 share. A slab plan is a one-wave plan of whole-K units, never a split-K or stream-K
plan: it replaces choose_fp32_plan's pick (stream-K included) only when modelled faster.

Row bias (Refinement 7): op(A) @ op(B) + bias, bias (N,) / (1, N) of A's dtype. Only the core that finishes a block adds
it (unsplit, the split-K / combine-tree root, a stream-K segment that starts at k = 0): its reader loads the block's bn
bias row tiles (row 0 only) with the first K window (cb_bias), and its compute adds them to the fp32 sum before the single
rounding — bf16: preloaded into DEST on dest_resident blocks, in the downcast otherwise (add_bias_bcast_rows); float32:
an SFPU row-broadcast add on the accumulators in DEST before the block's pack.

Every blocking knob is defined ONCE here (host constant or host-derived value) and reaches the
kernels as a compile-time / runtime arg; every CB capacity and loop trip count derives from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE = 32

# ---------------------------------------------------------------------------------------------------------------
# Blocking knobs (op_design.md → Blocking Model). Single source of truth: nothing below restates them.
# ---------------------------------------------------------------------------------------------------------------
A_CHUNK_DEPTH = 2  # cb_a_chunk depth, in K-windows (reader fills window k+1 while compute multiplies window k)
# cb_b_chunk depth, in K-windows (perf lamp L3, Refinement 6: 3). A third window lets the B stream run one window further
# ahead of compute; on the A-multicast path that keeps B streaming while the A panel is still being delivered (prefill
# 22.3 -> 20.6 us), elsewhere it is flat. It also enters the window-size cap C6 (STREAM_BYTES_MAX).
B_CHUNK_DEPTH = 3
OUT_BLOCK_DEPTH = 1  # cb_out_block depth, in output blocks
K_CHUNK_TILES_MAX = 8  # K-window cap (perf lamp L1)
# Bank stagger (perf lamp L4, Refinement 6): each core starts its B window's issue order at K tile
# (rank % k_chunk_tiles), so the grid's first requests of a window spread over the DRAM banks. False = in order.
B_BANK_STAGGER = False
# B window issue order (lamp L4): with transpose_b, column by column (each stored (N, K) row's K tiles are consecutive
# pages, so consecutive reads walk the DRAM banks round-robin) instead of K row by K row (bn reads in a row on one bank).
B_STORED_PAGE_ORDER = True
# B NoC balance (bf16_wide_n_noc_balance): 1 / B_NOC1_PERIOD of every core's B tiles are read on NoC1 (the writer's
# NoC, idle until the output exists), tile (k, c) iff (k + c + rank) % B_NOC1_PERIOD == 0: a share that walks every DRAM
# bank whatever bn is. NoC0 alone carries the whole grid's B responses: measured wide-N (1,1024)@(1024,16384)^T 86.7 ->
# 76.7 us, decode 18.1 -> 16.6, (1024)^3 59.0 -> 51.7 (periods 4 / 5 and column shares measured weaker).
B_NOC1_PERIOD = 3
# Carve-out (measured regression): a core whose B stream is under this many tiles keeps every read on NoC0 — the second
# NoC's barrier and issue overhead cost +4-15% on small latency-bound cells ((15,1000)@(1000,50)^T, attention).
# Row-slab plans keep the share whatever their B stream (S cores re-read each B panel: measured attention 20.4 -> 19.4
# us with it).
B_NOC1_MIN_TILES = 16
STREAM_BYTES_MAX = 512 * 1024  # L1 cap of the streaming windows (mechanism cap C6)
OUT_BLOCK_TILES_MAX = 64  # bm*bn cap: resident fp32 partial + output block (mechanism cap C5)
# A multicast along block-rows (regime bf16_out2d_mcast). False: every core reads its own A per K window and the
# blocking key counts A once per block (the pre-Refinement-3 bf16_out2d_dram delivery; the writer gets an absent
# channel, the reader a_from_writer = 0).
A_MCAST = True
A_MCAST_PREFIX = "a_mcast"  # named CT args a_mcast_ct_offset / a_mcast_rt_offset in the writer
# L1 cap of the resident A K-panel the multicast lands in (cb_a_chunk = num_k_chunks windows instead of A_CHUNK_DEPTH).
A_PANEL_BYTES_MAX = 256 * 1024
# Path gate: the multicast adds one serial hop (the injector's panel read + send before its receivers compute),
# measured at 0.5-1.6 us on latency-bound shapes ((15,1000)@w(50,1000)^T, (16,128,64)@(16,64,128)), and wins only by
# removing DRAM bytes. 1 MiB of A re-reads is ~2.6 us at the measured ~400 GB/s aggregate DRAM rate.
A_MCAST_MIN_SAVED_BYTES = 1024 * 1024
# A panel slices (bf16_a_multi_injector): the panel is multicast in S = min(A_MCAST_SLICES_MAX, K windows) slices of
# whole windows, one Flag channel each, every slice's DRAM reads issued up front, each slice sent as soon as it landed
# and pushed per window on arrival (measured on prefill (128,1024)@(1024,3072): 20.9 -> 19.9 us; transpose_a with the
# once-per-slice transpose 25.8 -> 20.4; S = 2 / 8 and one injector per slice or per multicast rectangle measured
# weaker). Also the semaphore count of the A channels (one per Flag channel, ids 0 .. S-1).
A_MCAST_SLICES_MAX = 4
# Carve-out (measured regression): a slice is at least this many bytes (fewer slices, down to one send of the whole
# panel). A slice send has a fixed cost of ~0.6 us (four 11 KiB slices took 4.8 us where one 44 KiB send took 2.3-3.0
# us), which a small panel cannot hide behind compute: float32 (1,1024)@(1024,1024)^T (split Gk = 3, 44 KiB panel) ran
# 15.7 us at S = 4, 15.4 at S = 2, 14.8 at S = 1 (HEAD's single send 14.9); 64 KiB panels measured S = 2 >= S = 4.
A_MCAST_SLICE_BYTES_MIN = 32 * 1024
# One injector per panel slice (Refinement 7, tall-M linears): slice s's channel has the group's core s % group as its
# fixed sender, so the panel's DRAM reads and multicasts spread over the group instead of queueing on its first core.
# Not with transpose_a_slice (the injector's compute transposes every slice). False: one injector per group.
A_MCAST_MULTI_INJECTOR = False

# 2D multicast (regime bf16_out2d_mcast2d, Refinement 7b): a B channel along block-columns next to the A channel along
# block-rows, on a 2D block -> core map (`mcast_2d_orientation`). False: the Refinement 7 schedule (A multicast only).
B_MCAST = True
B_MCAST_PREFIX = "b_mcast"  # named CT args b_mcast_ct_offset / b_mcast_rt_offset in the reader
A_STREAM_PREFIX = "a_stream"  # named CT args a_stream_ct_offset / a_stream_rt_offset in the reader (Refinement 7c)
# L1 caps of the resident whole-K panels on the 2D map (A: bm x K, B: K x bn; every slot written once). The A panel cap
# is wider than the 1D A_PANEL_BYTES_MAX: B no longer streams through B_CHUNK_DEPTH windows next to it.
A_PANEL_2D_BYTES_MAX = 512 * 1024
B_PANEL_BYTES_MAX = 384 * 1024
# L1 budget of the 2D map's per-core buffers: both resident panels, the bf16 output block, one row chunk of fp32 partial
# (the bias path) and the bias tiles. Compute packs the block chunk of rows by chunk of rows (no fp32 block
# accumulator), so the block may exceed the 1D cap C5 (OUT_BLOCK_TILES_MAX) up to OUT_BLOCK_2D_TILES_MAX: SDXL's wide
# linears (N = 2560 at M = 4096) then fit one block per core (12 x 8 on 11 x 10: 1088 KiB) instead of running two waves.
# 1152 KiB is the op's 1D worst case too (896 KiB + the 256 KiB split-K gather); Blackhole's CB region starts at ~130
# KiB of its 1536 KiB L1.
MCAST_2D_L1_BYTES_MAX = 1152 * 1024
OUT_BLOCK_2D_TILES_MAX = 128
# B panel slices (one Flag channel each, same rule as the A slices: whole windows, each >= A_MCAST_SLICE_BYTES_MIN). The
# 2D map's panels are one whole-K window, so B travels in one send.
B_MCAST_SLICES_MAX = 4
# A panel slices on the 2D map: the whole-K panel travels in row slices of whole subblock rows (each >=
# A_MCAST_SLICE_BYTES_MIN, at most this many, one Flag channel each), and compute multiplies each slice's rows as soon as
# it lands (panel_rows_block), so its output rows reach the writer while the next slice computes.
A_MCAST_2D_SLICES_MAX = 8
# Path gate (as A_MCAST_MIN_SAVED_BYTES): the B channel adds one serial hop and wins only by removing DRAM bytes, here
# the B re-reads of every block-row but one.
B_MCAST_MIN_SAVED_BYTES = 1024 * 1024
# Injector placement on the 2D map: True = on the sub-grid's diagonal (block-row m's A injector is its n_block
# m % num_blocks_n core, block-column n's B injector its m_block n % num_blocks_m core), so the injectors' DRAM reads and
# sends start from different rows and columns; False = the n_block-0 / m_block-0 cores (one row and one column).
MCAST_2D_DIAGONAL = True
# B injector offset on the diagonal map: block-column n's B injector is its m_block (n + shift) % num_blocks_m core, with
# shift = num_blocks_m // 2 (True) so that no core injects both A and B (an A injector's reader issues the A panel's NoC0
# reads right behind its B reads and its B multicast), or shift = 0 (False: the A and B diagonals coincide).
MCAST_2D_B_SHIFT = True
# One A injector per panel slice on the 2D map (slice s of block-row m injected by its core (s + m) % num_blocks_n with
# MCAST_2D_DIAGONAL, else s): the panel's DRAM reads spread over S cores of the block-row.
A_MCAST_2D_MULTI_INJECTOR = False
# A panel reads on the injector's READER (NCRISC, NoC0) on the 2D map: DRAM reads issued on NoC1 route against the bank
# geometry (measured ~200 GB/s aggregate for the block-rows' injectors, whatever their count); the reader hands each
# landed slice to the writer (cb_a_landed token), which multicasts it on NoC1. False: the writer reads A on NoC1.
A_READ_ON_READER = True
# With A_READ_ON_READER: the reader reads every slice (False) or the even slices, the writer the odd ones on NoC1 (True:
# the panel's DRAM reads ride both NoCs, and the B multicast shares NoC0 with half of them).
A_READ_SPLIT_NOCS = False
# Injector read-ahead on the 2D map: A slices whose DRAM reads are in flight ahead of the one being sent (the next one
# issued after each send); 0 = every slice's reads up front (the 1D A multicast's rule). Up-front issue blocks on the
# NoC's outstanding-read credits, so the first slice was sent only once most of the panel was on the wire.
A_READ_AHEAD_SLICES_2D = 2
# A reads after B on the 2D map (A_READ_ON_READER): when the block's compute is modelled longer than its A panel's
# delivery (compute-bound: the slices keep ahead of compute anyway), the reader issues the A panel's NoC0 reads only once
# its core's B panel is complete, so the B multicast does not share NoC0 with them and compute starts earlier.
# Modelled: the block's tile products at BLOCKING_TILE_PRODUCT_NS scaled by the fidelity's phases, vs the panel at
# A_INJECTOR_BYTES_PER_NS (one injector's NoC0 read rate, measured ~30 B/ns on SDXL's 480 KiB panels).
A_READ_AFTER_B = True
A_INJECTOR_BYTES_PER_NS = 30.0
MATH_FIDELITY_PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
# Early store drain on the 2D map: an A receiver's writer stores the output rows compute has finished between A slices
# (non-blocking) instead of after the whole panel. Measured on SDXL (4096,640)@w(640,640)^T: the early stores compete
# with the A delivery (DRAM and NoC1), which binds at HiFi2: 34.2 -> 38.9 us with the injectors draining too.
EARLY_STORE_DRAIN = False
# A bank stagger: the A injector of block-row m starts each row's K reads at tile m (wrapping). Block-row panels start
# on the same DRAM bank whenever bm * Kt % banks == 0, so injectors reading in lock-step queue on one bank at a time.
A_ISSUE_STAGGER = False

# Streamed rows on the 2D map (Refinement 7c, regime bf16_out2d_mcast2d_stream): when the block's whole-K A panel does
# not fit L1 (tall-M linears: (8192,640)@w(640,640)^T is a 24 x 2 block per core, a 960 KiB panel), only B stays
# resident (whole K, multicast once along the block-column) and A travels along the block-row in row slices of whole K
# through a ring of A_STREAM_DEPTH slots: the reader (NoC0) of the block-row's injector reads slice i into slot
# i % depth and multicasts it on channel i % depth with a readiness handshake (a receiver acks once its own slot is
# free), every core multiplies each slice's rows as it lands (panel_rows_block) and the writer stores the output rows
# while the next slices compute. So a core's rows are an M stream (the "M blocks per core": B reused across them, A
# streamed once), its output a row ring, and the block is not bounded by an output-block cap. False: those blockings
# take the 1D schedule (the Refinement 7b behaviour).
A_STREAM_2D = True
# Bytes of one A row slice (a whole number of compute sub-block rows, at least one): its multicast and handshake are
# the per-slice fixed costs, its size the ring's L1. Measured (HiFi3 + bias, no read-ahead, depth-first plan), us at
# 64 / 96 / 128 KiB: (8192,640)@w(640,640)^T 61 / 58 / 61, (4096,512)@(512,4096) 185 / 164 / 165,
# (16384,512)@w(512,512)^T 88-93 / 89-96 / 104-107, (1970,768)@w(3072,768)^T 92 / 96 / 96; the others flat.
A_STREAM_SLICE_BYTES = 96 * 1024
# Ring slots (one handshake channel = two semaphores each); reduced down to 2 when L1 is short. 2 / 3 / 4 within noise
# with no read-ahead.
A_STREAM_DEPTH = 3
# A slices whose DRAM reads the injector keeps in flight ahead of the one it sends (at most depth - 1). Measured slower
# with any read-ahead: (8192,640)@w(640,640)^T 76 / 75 / 59 us at 2 / 1 / 0, (8192,2560)@w(640,2560)^T 206 / 200 / 185
# (the next slice's DRAM responses share the injector's NoC0 port with the slice's multicast).
A_STREAM_READ_AHEAD = 0
# When L1 is short: keep the ring's depth and shrink the slices first (True), or the reverse (False). Measured
# (8192,640)@w(5120,640)^T: one-row slices in 3 slots 356 us against two-row slices in 2 slots 390.
A_STREAM_DEPTH_FIRST = True
# Output ring in A slices' rows (compute packs a slice's rows while the writer stores the previous ones). 3 against 2:
# (8192,640)@w(640,640)^T 60 -> 58 us, (16384,512)@w(512,512)^T 92 -> 89; 1: (8192,640)@w(5120,640)^T +5%.
OUT_STREAM_DEPTH_SLICES = 3
# The resident B panel's cap on the streamed map (whole K x bn).
B_PANEL_STREAM_BYTES_MAX = 768 * 1024
# Block-grid extents the blocking search tries for the streamed map's large blocks (a grid axis is at most this long).
MCAST_2D_GRID_DIM_MAX = 16
# K-streamed panels on the 2D map (Refinement 7c, regime bf16_out2d_mcast2d_kstream): when not even B's whole-K panel
# fits (long K: (2048,5120)@w(1280,5120)^T, (4096,4096)@w(1024,4096)^T), both operands travel in K windows: A's
# bm x kw window along the block-row and B's kw x bn window along the block-column, each through a ring of slots with
# a readiness handshake (the reader of the row's / column's injector reads a window on NoC0 and multicasts it once every
# receiver has a free slot), and compute accumulates the windows into the block's fp32 partial (the 1D path's
# matmul_accumulate_block + downcast_block). One block per core within the 1D block cap C5. False: those blockings take
# the 1D schedule.
K_STREAM_2D = True
# K tiles per window (balanced windows of at most this many). Measured (HiFi3 + bias), us at 4 / 6 / 8 / 10 / 12 / 16:
# (2048,5120)@w(1280,5120)^T 204 / 182 / 171 / 176 / 175 / 187, (4096,4096)@w(1024,4096)^T 256 / 247 / 227 / 264 /
# 264 / 253, (1500,5120)@w(1280,5120)^T 192 / 164 / 151 / 152 / 145 / 159.
K_STREAM_WINDOW_TILES_MAX = 8
K_STREAM_A_DEPTH = 3  # A ring slots (one handshake channel = two semaphores each); 2 / 2 within noise of 3 / 3
K_STREAM_B_DEPTH = 3  # B ring slots
# Windows whose DRAM reads an injector keeps in flight ahead of the one it sends (< depth). Measured slower with any
# read-ahead (as the streamed rows'): (1500,5120)@w(1280,5120)^T 170 / 158 / 151 us at 2 / 1 / 0,
# (4096,4096)@w(1024,4096)^T 236 / 232 / 227.
K_STREAM_READ_AHEAD = 0
# N blocks per core on the K-streamed map (wide N: (2048,1280)@w(10240,1280)^T): when the block-columns outnumber the
# grid, each core runs S consecutive blocks of its block-row (S divides num_blocks_n; the smallest S whose core grid
# fits): B's windows are each block's own, A's are re-streamed (re-read and re-multicast) for every block, so A crosses
# DRAM S times. At most this many blocks per core.
K_STREAM_N_SUBBLOCKS_MAX = 8

# DRAM-aware output blocking (perf lamps L2 / L9, Refinement 6; regime bf16_out2d_dram / _mcast only). The occupancy-
# first key (fewest waves, then the busiest core's output tiles) ignores operand re-reads: on (1024)^3 it picks 1x11
# blocks that read B 32 times (176 us; 4x4 runs 61 us). Cost model, fitted on forced blockings of (1024)^3 and
# (4096,512)@(512,4096) on Blackhole (within ~10% on all 13 points): the busiest core's tile products at
# BLOCKING_TILE_PRODUCT_NS plus every DRAM crossing (A, B re-reads and C) at the aggregate BLOCKING_DRAM_BYTES_PER_NS,
# ADDED (compute and the DRAM stream do not overlap well enough for max() to fit). The model's pick replaces the
# occupancy pick only when it predicts >= DRAM_AWARE_MIN_GAIN x and the occupancy pick is predicted to take
# >= DRAM_AWARE_MIN_NS: small latency-bound shapes (fixed costs the model leaves out) keep their measured-best blocks.
DRAM_AWARE_BLOCKING = True
BLOCKING_TILE_PRODUCT_NS = 44.0  # one bf16 32x32x32 tile product at HiFi4 (prefill 4x1 block: 5.6 us / 128)
BLOCKING_DRAM_BYTES_PER_NS = 470.0  # aggregate DRAM read rate of the full grid (decode / split-K B streams)
DRAM_AWARE_MIN_GAIN = 1.1
DRAM_AWARE_MIN_NS = 20_000.0

# Split-K (regime bf16_splitk_combine, Refinement 5): when the output tiles fill at most half the grid, the dependent K
# axis is split over Gk cores per output block and the fp32 partials are combined across cores. False: every bfloat16
# shape takes bf16_out2d_dram / bf16_out2d_mcast (the Refinement 4 schedule).
SPLIT_K = True
K_SLICE_MIN_TILES = 8  # smallest K slice worth a core (one K-window at K_CHUNK_TILES_MAX)
GATHER_TILES_MAX = 64  # cb_partial_gather cap in fp32 tiles: (Gk - 1) * bm * bn <= 64 (256 KiB)
# Semaphore the split-K root's reader waits on (one increment per peer partial landed in its cb_partial_gather). Above
# the A multicast channels' ids (one Flag channel per panel slice, attached from id 0). The float32 split plans can run
# the A multicast and the gather at once.
SEM_PARTIAL_GATHER = A_MCAST_SLICES_MAX
# The 2D map (Refinement 7b) has no gather: its A channels take ids 0 .. S_a - 1, its B channels the next S_b.
NUM_PROGRAM_SEMAPHORES = 16  # per-core program semaphores (tt_metal NUM_SEMAPHORES)
# Role of a core's K slice (compute / reader / writer runtime arg).
K_SLICE_WHOLE = 0  # no split: the core's K range is the whole K; it downcasts and stores its block
K_SLICE_ROOT = 1  # split-K root (the last, shortest K slice): gathers the peers' partials, combines, downcasts, stores
K_SLICE_PEER = 2  # split-K peer: hands its fp32 partial to the root (writer unicast + semaphore increment)

# Perf-only ablation (the /perf-measure methodology: stub a stage's payload, keep its synchronization). Preprocessor
# defines applied to all three kernels; EMPTY in production, and the output is wrong by design under any of them:
#   ATEN_MM_ABLATE_B_READ   reader: B window reads skipped (reserve / barrier / push kept)
#   ATEN_MM_ABLATE_A_READ   reader / A-multicast injector: A DRAM reads skipped
#   ATEN_MM_ABLATE_A_MCAST  writer: no A multicast send / receive (the panel is pushed as is)
#   ATEN_MM_ABLATE_STORE    writer: output tile writes skipped
#   ATEN_MM_ABLATE_BIAS_READ reader: row-bias tile reads skipped (reserve / push kept)
#   SKIP_COMPUTE            matmul_block helper's own switch: the matmul LLK call elided
PERF_ABLATION_DEFINES = ()

# fp32 DEST tile budget (mechanism cap C1): 4 tiles at half-sync, 8 with dst_full_sync_en.
DEST_TILES_FP32_HALF_SYNC = 4
DEST_TILES_FP32_FULL_SYNC = 8

# fp32_sfpu_rank1 (Refinement 2). The engine keeps its accumulators in DEST for the whole K range and packs once per
# block, so half-sync's math/pack overlap buys nothing there: it always runs full-sync DEST (whatever the caller's
# dst_full_sync_en — a perf-only knob, like math_fidelity, which this engine also ignores), which admits blocks up to
# bn = 4 under C10. Price of one 32x32x32 tile product by the splat reuse J = bn of the SFPU kernel it selects
# (single / pair / pair + single / quad), measured in us on Blackhole (prefill (128,1024)@(1024,3072) forced
# blockings, test_aten_mm_perf.py::test_aten_mm_perf_fp32_blocking). Used as relative weights only: the engine is
# compute-bound, so the busiest core's compute decides the block shape. Re-measured in Perf 1 after the unrolled /
# look-ahead / SFPLOADMACRO rank-1 kernels (was {1: 8.8, 2: 4.7, 3: 6.0, 4: 3.5}): 1x1 6.25, 3x1 5.99, 1x2 3.97,
# 2x2 3.51, 1x3 4.55, 1x4 2.71 us per tile product (busiest core, whole op).
FP32_SFPU_FULL_SYNC = True
FP32_SFPU_TILE_COST = {1: 6.1, 2: 3.8, 3: 4.6, 4: 2.7}
# Valid rows: the SFPU sweeps only an A tile's valid rows, so a tile product with `rows` valid rows costs
# FP32_TILE_FIXED_US (B staging + per-tile overhead, row-independent) plus the row-proportional rest of the full-tile
# cost (`fp32_tile_us`). Fitted on the current kernels (perf_experiments/fp32_compose/model_fit.py).
FP32_TILE_FIXED_US = 0.26

# Split-K on the float32 engine (fp32_split_k). Joint (blocking, Gk, combine-tree fan-in) choice by modelled device
# time (`choose_fp32_plan`): a block's K slices run in parallel, then each combine-tree node waits for its children's
# partials (slowest child + FP32_HOP_US + its NoC ingress at FP32_INCAST_BYTES_PER_US), folds them at FP32_FOLD_US per
# fp32 tile, and the root packs + stores (FP32_PACK_STORE_US, with the pipeline fill). A plan the A multicast serves
# starts computing after its serial hop FP32_A_MCAST_US (the injector's panel read + send). Every plan (split or not) is
# floored by its B stream: the busiest core's B tiles at FP32_STREAM_TILE_US each (one core's reader is latency-bound:
# measured ~0.7-1 us per fp32 tile on decode-like shapes, whatever the window) and by the whole plan's DRAM bytes at
# FP32_DRAM_BYTES_PER_US. Fitted on forced plans of the current kernels
# (perf_experiments/fp32_compose/model_fit.py).
FP32_GATHER_TILES_MAX = 128  # cb_partial_gather cap in fp32 tiles (512 KiB): a node's children * bm * bn
FP32_SPLIT_MIN_GAIN = 1.1  # split only when modelled at least this much faster than the unsplit pick (model error)
FP32_FAN_IN_MAX = 16  # combine-tree fan-ins considered: 2..FP32_FAN_IN_MAX, and the flat combine (fan-in = Gk)
FP32_FOLD_US = 0.12
FP32_HOP_US = 0.5
FP32_INCAST_BYTES_PER_US = 90_000.0
FP32_PACK_STORE_US = 2.0
FP32_STREAM_TILE_US = 0.7
FP32_DRAM_BYTES_PER_US = 350_000.0
FP32_A_MCAST_US = 4.0
# K-window cap on split float32 shapes: compute starts after the first A / B tile lands instead of after the slice's
# whole window (measured vs a cap of 8 on the current kernels: (64,4096)@(4096,64) 33.4 -> 29.2 us, (4,64,2048)@
# (4,2048,64) 52.8 -> 42.2, (1,1024)@(1024,3072) at 1x2 Gk=2 41.4 -> 33.9; (2,15,1024)@(1024,512)^T 35.2 -> 28.7).
FP32_SPLIT_K_CHUNK_TILES_MAX = 1
# K-window size on unsplit float32 plans (Perf 1, fp32_prefill_b_startup): about FP32_B_WINDOW_TILES B tiles per
# window (max(1, FP32_B_WINDOW_TILES // bn) K tiles). With 8-tile windows (128 KiB of fp32 B on 1x4 blocks) and a
# 3-window ring, the cores the DRAM / NoC stream serves first filled their whole ring before the last ones got their
# first window, so their ~250 us of SFPU work started up to ~85 us late (UNPACK compute_fp32_first_wait 92.7 us max).
# Measured on golden fp32 prefill (128,1024)@(1024,3072): 8-tile 343.5 us, 4 293.1, 2 270.0, 1 266.0; decode
# (1,1024)@(1024,3072)^T: 4-tile windows at bn = 1 36.7 us vs 1-tile 39.9.
FP32_B_WINDOW_TILES = 4
# Stream-K on the float32 engine (fp32_stream_k): the (block, K tile) units of the whole output are cut into
# contiguous ~equal runs, one per core of the full grid; a block cut across cores combines its fp32 partials on the
# core holding its K head (the split-K gather / fold machinery).
FP32_SEGMENT_US = 1.0  # per extra segment of a core's run: restore + pack + accumulator zero + pipeline refill
# Start-up of a stream-K plan: every core of the full grid reads its own A next to its B for its first window (no A
# multicast), so the first windows land later than on the unsplit / split plans (measured first-window wait, median /
# max: prefill 7.2 / 10.5 us vs 4.3 / 5.1; (8,15,512)@(8,512,256) 5.7 / 9.1 vs 4.2 / 6.7).
FP32_STREAM_K_STARTUP_US = 3.0
# Splat words (Perf 2, fp32_splat_words): the UNPACK RISC builds the next K tile's SFPLOADI words of the tile quad /
# tile pair sweep, so the math RISC only loads and pushes them (bit-identical; prefill (128,1024)@(1024,3072) stream-K
# 215.8 -> 211.5 us, ta1 220.3 -> 212.0, long-K (64,4096)@(4096,64) 28.1 -> 26.4). Every plan whose block is a tile
# quad (bn = 4) or pair (bn = 2). Not bn = 1: the single sweep is faster than the builder (forced 7x1 blocks 0.93x);
# not bn = 3: its pair and single splat different registers per row (inexpressible). Carve-out (measured regression):
# tile quads on split-K combine-tree plans keep the plain path — their slices are a few K tiles in 1-tile windows, so
# the next K tile's A has rarely landed when UNPACK checks it (words used on <= 25 of 168 K tiles) and the protocol
# only costs: (2,15,1024)@w(512,1024)^T 27.0 -> 27.95 us median (+3.5%; +3.1..4.1% in 3 earlier sessions); split-K
# pairs gain (long-K above), stream-K quads gain (prefill). Plans without the A multicast keep
# FP32_SPLAT_WORDS_A_CHUNK_DEPTH K windows of A (A_CHUNK_DEPTH = 2 leaves the next window in flight when UNPACK checks
# it: no words for that K tile).
FP32_SPLAT_WORDS_BN = (2, 4)
FP32_SPLAT_WORDS_A_CHUNK_DEPTH = 3
# Row slabs on the float32 engine (Perf 2, fp32_row_split): when the chosen plan's whole-K-tile units cannot fill the
# grid, each bm x bn block is cut into S slabs of consecutive padded rows (each at most one tile's 32 rows), one slab
# per core. Output rows are independent: no combine, no change to any summation order (bit-identical up to the K
# rotation's per-core start). A slab's rows are folded mod 32 into ONE 1 x bn set of DEST accumulators (a slab
# straddling two A tiles of the block uses disjoint row slots), so B is staged once per K tile whatever bm is; the
# writer stores each output tile's slab rows as face-row segments of the packed tile. Chosen when modelled
# FP32_ROW_SPLIT_MIN_GAIN x faster than the plan choose_fp32_plan picked, stream-K included (`choose_fp32_row_split`).
# Measured on HEAD 9d626abf2e0 (stream-K + splat words): float32 attention (16,128,64)@(16,64,128) 21.7 -> 19.4 us
# (2x4 blocks, 3 slabs: 96 cores), ta / tb variants -8..-11%, (8,128,64)@(8,64,128) -17%, (16,128,128)@(16,128,128)
# -17% (over stream-K); stream-K stays ahead from Kt = 6 (forced slabs +4.5% at Kt = 6, +2.8% at 8, +11% at 32), and
# every plan the row split leaves alone is flat.
FP32_ROW_SPLIT_MIN_GAIN = 1.1


def fp32_row_align(bn):
    """Row granularity of a slab boundary inside an A tile: the quad kernel sweeps one row per step, the pair kernel
    row pairs (r0 even), the single kernel row groups of four (bn = 1, and bn = 3 = pair + single)."""
    return 1 if bn == 4 else (2 if bn == 2 else 4)


def slab_bounds(tile_rows, num_slabs, align):
    """Padded block-row boundaries [b_0 = 0, ..., b_S = bm * 32] of `num_slabs` slabs of one block whose A tiles hold
    `tile_rows` valid rows each (0 past the tensor): balanced by valid rows, every inner boundary at the nearest
    multiple of `align` rows inside its tile. None when a slab would hold no valid row or span more than 32 padded rows
    of the block's present tiles (its rows would collide in the folded accumulators)."""
    total = sum(tile_rows)
    bounds = [0]
    for s in range(1, num_slabs):
        target = (2 * s * total + num_slabs) // (2 * num_slabs)  # round(s * total / num_slabs)
        acc = 0
        for i, v in enumerate(tile_rows):
            if target < acc + v:
                bounds.append(i * TILE + min((2 * (target - acc) + align) // (2 * align) * align, v))  # nearest
                break
            acc += v
        else:
            return None
    bounds.append(len(tile_rows) * TILE)
    present_end = TILE * sum(1 for v in tile_rows if v > 0)
    for lo, hi in zip(bounds, bounds[1:]):
        if slab_valid_rows(tile_rows, lo, hi) == 0 or min(hi, present_end) - lo > TILE:
            return None
    return bounds


def slab_valid_rows(tile_rows, lo, hi):
    """Valid rows of padded block rows [lo, hi)."""
    return sum(max(0, min(hi - i * TILE, v) - max(lo - i * TILE, 0)) for i, v in enumerate(tile_rows))


def slab_a_tiles(tile_rows, lo, hi):
    """A tiles of the block that padded rows [lo, hi) touch (and the reader loads)."""
    return sum(1 for i, v in enumerate(tile_rows) if v > 0 and lo < (i + 1) * TILE and hi > i * TILE)


def fp32_row_split_plan(geometry, bm, bn, num_slabs, tile_bytes, transpose_b=False):
    """Modelled (cost_us, compute_us, bounds per m-block) of a row-slab plan, or None when a block cannot be cut so.
    A slab costs its K tiles x bn x (FP32_TILE_FIXED_US + its valid-row share of the rest of FP32_SFPU_TILE_COST[bn])
    — the B staging is paid once per K tile whatever bm is — floored like every fp32 plan by its B stream and its DRAM
    traffic (every slab reads its block's B panel and the A tiles it touches), after its pipeline fill (every slab's
    first window: the B re-reads make it longer than the unsplit plan's) and before its pack + store tail."""
    kt, mt, nt, groups = geometry.tensor_k_tiles, geometry.group_m_tiles, geometry.tensor_n_tiles, geometry.batch_groups
    num_blocks_m, num_blocks_n = div_up(mt, bm), div_up(nt, bn)
    align = fp32_row_align(bn)
    bounds, rows_max, a_tiles = [], 0, 0
    for m_block in range(num_blocks_m):
        tile_rows = [geometry.m_tile_rows(m_block * bm + i) for i in range(bm)]
        b = slab_bounds(tile_rows, num_slabs, align)
        if b is None:
            return None
        for lo, hi in zip(b, b[1:]):
            rows_max = max(rows_max, slab_valid_rows(tile_rows, lo, hi))
            a_tiles += slab_a_tiles(tile_rows, lo, hi)
        bounds.append(tuple(b))
    compute = kt * bn * (FP32_TILE_FIXED_US + rows_max / TILE * (FP32_SFPU_TILE_COST[bn] - FP32_TILE_FIXED_US))
    dram_tiles = groups * num_blocks_n * kt * (a_tiles + num_blocks_m * num_slabs * bn) + groups * mt * nt
    dram = dram_tiles * tile_bytes / FP32_DRAM_BYTES_PER_US
    k_chunk = min(kt, fp32_k_chunk_max(bn, False, transpose_b))
    num_units = groups * num_blocks_n * num_blocks_m * num_slabs
    fill = fp32_first_window_us(num_units, 1, k_chunk * a_tiles / (num_blocks_m * num_slabs), k_chunk * bn, tile_bytes)
    return fill + FP32_PACK_STORE_US + fp32_plan_us(compute, kt * bn, dram, False), compute, tuple(bounds)


def fp32_first_window_us(num_units, units_per_core, a_tiles_per_window, b_tiles_per_window, tile_bytes):
    """Pipeline fill of an fp32 plan: every core waits for its first A / B window before its SFPU starts, and the grid's
    first windows arrive together through DRAM at FP32_DRAM_BYTES_PER_US (measured on attention (16,128,64)@(16,64,128):
    first window landed max 4.5 us on 64 cores x 5 tiles, 6.5-7.7 us on 96 cores x 5.3 tiles)."""
    cores = div_up(num_units, units_per_core)
    return cores * (a_tiles_per_window + b_tiles_per_window) * tile_bytes / FP32_DRAM_BYTES_PER_US


def fp32_chosen_plan_us(geometry, num_grid_cores, plan, a_shared, tile_bytes, transpose_b):
    """Modelled device time of a plan choose_fp32_plan returned (unsplit, split-K or stream-K), priced as it prices
    them, plus its pipeline fill (`fp32_first_window_us`) and, unsplit, the pack + store tail the split / stream-K
    pricing already carries (FP32_PACK_STORE_US), so that a row-slab plan compares like for like with any of them."""
    bm, bn, gk, slice_tiles, fan_in, stream_k = plan
    kt = geometry.tensor_k_tiles
    nb = geometry.batch_groups * div_up(geometry.group_m_tiles, bm) * div_up(geometry.tensor_n_tiles, bn)
    block_us = bm * bn * fp32_tile_us(geometry, bm, bn)
    if stream_k:
        # Every core of the grid reads its own A next to its B (no A multicast); the later first windows of the full
        # grid are FP32_STREAM_K_STARTUP_US inside fp32_stream_k_us, as choose_fp32_plan prices them.
        k_chunk = min(kt, fp32_k_chunk_max(bn, False, transpose_b))
        compute, busiest, _ = fp32_stream_k_us(nb, kt, num_grid_cores, bm * bn, block_us)
        fill = fp32_first_window_us(min(nb * kt, num_grid_cores), 1, bm * k_chunk, k_chunk * bn, tile_bytes)
        return fill + fp32_plan_us(compute, busiest * bn, fp32_dram_us(geometry, bm, bn, False, tile_bytes), False)
    k_chunk = min(slice_tiles, fp32_k_chunk_max(bn, gk > 1, transpose_b))
    if gk == 1:
        waves = div_up(nb, num_grid_cores)
        shared = a_shared(bm, bn, nb, kt)
        fill = fp32_first_window_us(nb, waves, 0 if shared else bm * k_chunk, k_chunk * bn, tile_bytes)
        return (
            fill
            + FP32_PACK_STORE_US
            + fp32_plan_us(
                waves * kt * block_us,
                waves * kt * bn,
                fp32_dram_us(geometry, bm, bn, shared, tile_bytes),
                shared,
            )
        )
    shared = a_shared(bm, bn, nb * gk, slice_tiles)
    fill = fp32_first_window_us(nb * gk, 1, 0 if shared else bm * k_chunk, k_chunk * bn, tile_bytes)
    compute = fp32_split_us(gk, fan_in, slice_tiles, kt, bm * bn, block_us)
    return fill + fp32_plan_us(compute, slice_tiles * bn, fp32_dram_us(geometry, bm, bn, shared, tile_bytes), shared)


def choose_fp32_row_split(geometry, num_grid_cores, dest_tiles, plan, a_shared, tile_bytes, transpose_b):
    """(bm, bn, slab bounds per m-block) of the best row-slab plan (S >= 2 slabs per block, one slab per core, a slab's
    1 x bn accumulators + bn staged B tiles within the DEST cap C10), or None unless it is modelled
    FP32_ROW_SPLIT_MIN_GAIN x faster than `plan` (choose_fp32_plan's pick: unsplit, split-K or stream-K). Ties: the
    shorter compute path, then the smaller bm (fewer A tiles per window), then the wider bn.
    A slab plan is one wave of whole-K units (nb * S <= G, S >= 2: nb <= G / 2), stream-K needs nb * Kt > G units; a
    shape can admit both (Kt >= 3), and then the two are priced against each other here."""
    kt, mt, nt, groups = geometry.tensor_k_tiles, geometry.group_m_tiles, geometry.tensor_n_tiles, geometry.batch_groups
    best = None
    for bn in range(1, min(nt, 4) + 1):
        if not block_fits(REGIME_FP32_SFPU_RANK1, 1, bn, dest_tiles):
            continue
        for bm in range(1, mt + 1):
            nb = groups * div_up(mt, bm) * div_up(nt, bn)
            # S slabs of <= 32 padded rows must cover the block's bm tiles: S >= bm.
            for num_slabs in range(max(2, bm), num_grid_cores // nb + 1):
                priced = fp32_row_split_plan(geometry, bm, bn, num_slabs, tile_bytes, transpose_b)
                if priced is None:
                    continue
                cost, compute, bounds = priced
                key = (cost, compute, bm, -bn)
                if best is None or key < best[0]:
                    best = (key, (bm, bn, bounds))
    if best is None:
        return None
    chosen_us = fp32_chosen_plan_us(geometry, num_grid_cores, plan, a_shared, tile_bytes, transpose_b)
    if best[0][0] * FP32_ROW_SPLIT_MIN_GAIN < chosen_us:
        return best[1]
    return None


def fp32_k_chunk_max(bn, split, transpose_b):
    """K-window cap of a float32 plan: 1 K tile on split plans (FP32_SPLIT_K_CHUNK_TILES_MAX), else about
    FP32_B_WINDOW_TILES B tiles per window. One rule for both B layouts: the transpose_b bn = 1 carve-out (8-tile
    windows) is gone since the per-core K rotation (`k_rotation_period`) spreads the grid's B reads over the DRAM banks
    (Perf 2: fp32 decode (1,1024)@(1024,3072)^T 35.4 -> 31.4 us, ta1 35.0 -> 32.5 us with 4-tile windows + rotation)."""
    del transpose_b  # one window rule for both B layouts (kept in the signature: callers pass the plan's flags)
    if split:
        return FP32_SPLIT_K_CHUNK_TILES_MAX
    return max(1, FP32_B_WINDOW_TILES // bn)


def k_rotation_period(core_k_chunks, k_chunk_tiles, first_slice_windows, num_dram_banks):
    """Distinct K-window starts of the float32 engine's per-core K rotation (Perf 2, fp32_tb1_bank_spread): core `rank`
    streams its windows starting at window rank % period and wraps (the reader's B and own-A windows and the compute's
    K order rotate together). Without it every core walks K from 0 in lock-step, and with transpose_b (B stored (N, K):
    tile (k, n) at page n*Kt + k) a window's tiles all sit on bank k % banks whenever Kt % banks == 0, so the grid reads
    one DRAM bank at a time (fp32 prefill (128,1024)@w(3072,1024)^T first-window wait 20.5 us median, 295.7 -> 275.6 us
    with the rotation; tb0 flat; attention -6..8%).

    period = min(the core's windows, the windows of its first A-multicast slice (the panel lands in K order: a later
    start would wait for a later slice), the window's distinct bank phases banks / gcd(k_chunk_tiles, banks))."""
    period = min(core_k_chunks, num_dram_banks // gcd(k_chunk_tiles, num_dram_banks))
    if first_slice_windows is not None:
        period = min(period, first_slice_windows)
    return max(1, period)


# ---------------------------------------------------------------------------------------------------------------
# CB indices (semantic names; op_design.md → Circular Buffers)
# ---------------------------------------------------------------------------------------------------------------
CB_A_CHUNK = 0  # A K-window tiles (reader -> compute)
CB_B_CHUNK = 1  # B K-window tiles (reader -> compute)
CB_PARTIAL_ACC = 2  # fp32 running sum of one output block (compute -> compute)
CB_OUT_BLOCK = 3  # a.dtype output block (compute -> writer)
# Stored A tiles (reader / writer -> compute), bfloat16 with transpose_a only: an ALIAS of cb_a_chunk (one CBDescriptor,
# two format descriptors, same page size and quanta, so the two FIFOs stay in lockstep). Compute waits a window here,
# transposes it in place into cb_a_chunk (op_design.md → R5 `transpose_a_window`) and pops it once the multiply popped
# cb_a_chunk. The float32 engine reads stored tiles transposed (address arithmetic), so it never allocates this id.
CB_A_STORED = 4
# Split-K root only (Refinement 5): the peers' fp32 partials, (Gk - 1) blocks, landed by the peers' writers (NoC
# unicast into the same L1 address on the root: one CB descriptor for the whole grid) and pushed by the root's reader
# once its semaphore counts Gk - 1 arrivals; the root's compute folds them onto its own partial. Peers hand their
# partial to the writer straight from cb_partial_acc (no handoff copy: on a peer the writer is cb_partial_acc's one
# consumer, on a root / unsplit core the downcast is), so op_design's cb_partial_handoff (id 5) is not allocated.
CB_PARTIAL_GATHER = 6
# bfloat16 transpose_a with the A multicast, injector only: compute -> writer "slice transposed" token (one small page),
# so the writer multicasts a slice only after its compute transposed it in place (transpose_a_slice).
CB_A_TOKEN = 7
CB_A_TOKEN_PAGE_BYTES = 64  # a token carries no payload
# float32 splat words (fp32_splat_words), UNPACK -> MATH: 2 ring slots x bm A tiles of SFPLOADI word pairs (8 KiB per
# A tile: 32 rows x 32 sweep positions x 2 words), built one K tile ahead of the rank-1 sweep.
CB_SPLAT_WORDS = 8
SPLAT_WORDS_TILE_BYTES = 8192
# Row bias (Refinement 7; reader -> compute): the bn bias tiles of a block's N range (row 0 of each stored tile holds the
# values; the other rows of a 1-D bias tile are padding and never read), loaded once per block that adds the bias and
# kept for every M tile of the block. Only the core that finishes a block adds it: an unsplit core, the split-K root /
# combine-tree root, a stream-K segment that starts at k = 0 (never a peer's partial).
CB_BIAS = 9
# 2D map with A_READ_ON_READER (Refinement 7b; reader -> writer, A injector only): one "slice landed" token per A panel
# slice the reader read on NoC0; the writer multicasts the slice once it pops the token.
CB_A_LANDED = 10
BIAS_DEPTH_BLOCKS = 2  # cb_bias depth in blocks: the next block's bias lands while this block computes
# bf16 blocks that downcast through cb_partial_acc (bias_downcast_block). True: the fp32 partial is reloaded losslessly
# into DEST and the SFPU adds the bias row there (one rounding of the exact fp32 sum). False: the FPU
# add_bias_bcast_rows helper reads the partial through the 19-bit SrcA. dest_resident blocks always preload the bias
# into DEST (exact either way).
BIAS_DOWNCAST_EXACT = False

NUM_CIRCULAR_BUFFERS = 64  # length of the per-CB unpack_to_dest_mode table

REGIME_BF16_OUT2D_DRAM = "bf16_out2d_dram"
REGIME_BF16_SPLITK_COMBINE = "bf16_splitk_combine"
REGIME_FP32_SFPU_RANK1 = "fp32_sfpu_rank1"


def div_up(numerator, denominator):
    return -(-numerator // denominator)


def splitk_applies(geometry, num_grid_cores):
    """Predicate of bf16_splitk_combine: the output tiles fill at most half the grid (so every block gets >= 2 K slices)
    and K holds at least two minimum slices."""
    output_tiles = geometry.batch_groups * geometry.group_m_tiles * geometry.tensor_n_tiles
    return SPLIT_K and 2 * output_tiles <= num_grid_cores and geometry.tensor_k_tiles >= 2 * K_SLICE_MIN_TILES


def select_regime(dtype, geometry=None, num_grid_cores=None) -> str:
    """op_design.md → Regime selection function (pinned)."""
    if dtype == ttnn.float32:
        return REGIME_FP32_SFPU_RANK1
    if geometry is not None and splitk_applies(geometry, num_grid_cores):
        return REGIME_BF16_SPLITK_COMBINE
    return REGIME_BF16_OUT2D_DRAM


def choose_k_split(tensor_k_tiles, num_blocks, num_grid_cores, block_tiles):
    """K slices per output block (regime bf16_splitk_combine): as many as the grid holds (one unit per core), each
    at least ~K_SLICE_MIN_TILES, with the root's gather buffer ((Gk - 1) blocks) within GATHER_TILES_MAX. Slices are
    ceil(Kt / Gk) tiles; the last one is shorter when Gk does not divide Kt (Gk is re-derived so none is empty).

    Returns (num_k_slices, k_slice_tiles); (1, Kt) means no split.
    """
    num_k_slices = min(
        num_grid_cores // num_blocks,
        div_up(tensor_k_tiles, K_SLICE_MIN_TILES),
        1 + GATHER_TILES_MAX // block_tiles,
    )
    if num_k_slices < 2:
        return 1, tensor_k_tiles
    k_slice_tiles = div_up(tensor_k_tiles, num_k_slices)
    return div_up(tensor_k_tiles, k_slice_tiles), k_slice_tiles


def block_fits(regime, bm, bn, dest_tiles):
    """Block-size bound of a regime: the resident-block L1 cap C5 (bf16) or the DEST cap C10 (fp32: bm*bn
    accumulators + bn staged B tiles resident in DEST for the whole K range)."""
    if regime == REGIME_FP32_SFPU_RANK1:
        return bn * (bm + 1) <= dest_tiles
    return bm * bn <= OUT_BLOCK_TILES_MAX


def a_panel_bytes(bm, core_k_tiles, bn, tile_a, tile_b, k_chunk_max=None):
    """Bytes of one core's A K-panel as laid out in cb_a_chunk: num_k_chunks windows of bm x k_chunk_tiles."""
    k_chunk_tiles, num_k_chunks, _ = choose_k_chunking(core_k_tiles, bm, bn, tile_a, tile_b, k_chunk_max)
    return num_k_chunks * bm * k_chunk_tiles * tile_a


def a_mcast_applies(num_blocks, num_grid_cores, num_blocks_n, panel_bytes):
    """The A multicast's group mapping is static only when every core owns exactly one block (one wave): the
    block-row of `num_blocks_n` consecutive block ids is then a run of `num_blocks_n` consecutive cores. A block-row
    of one block has nobody to share with. The panel the multicast lands in must fit its L1 cap, and the A re-reads
    it removes ((num_blocks_n - 1) per block-row) must outweigh its serial hop (A_MCAST_MIN_SAVED_BYTES)."""
    num_block_rows = num_blocks // num_blocks_n
    saved_bytes = num_block_rows * (num_blocks_n - 1) * panel_bytes
    return (
        A_MCAST
        and num_blocks <= num_grid_cores
        and num_blocks_n > 1
        and panel_bytes <= A_PANEL_BYTES_MAX
        and saved_bytes >= A_MCAST_MIN_SAVED_BYTES
    )


def a_mcast_slices(num_k_chunks, panel_bytes, slices_max=None):
    """Slices a K-panel is multicast in: whole K windows, at most `slices_max` (A_MCAST_SLICES_MAX for A; one channel
    each), each at least A_MCAST_SLICE_BYTES_MIN (at least one slice: the whole panel)."""
    slices_max = A_MCAST_SLICES_MAX if slices_max is None else slices_max
    return max(1, min(slices_max, num_k_chunks, panel_bytes // A_MCAST_SLICE_BYTES_MIN))


def mcast_2d_orientation(num_blocks_m, num_blocks_n, grid_x, grid_y):
    """Placement of the 2D block -> core map on a sub-grid at the grid's origin: "nm" = block (m, n) on core
    (x = n, y = m) (block-rows are rows of the sub-grid), "mn" = on core (x = m, y = n) (block-rows are columns), or
    None when the block grid fits neither way. "nm" first."""
    if num_blocks_n <= grid_x and num_blocks_m <= grid_y:
        return "nm"
    if num_blocks_m <= grid_x and num_blocks_n <= grid_y:
        return "mn"
    return None


def mcast_2d_topology(batch_groups, num_blocks_m, num_blocks_n, grid_x, grid_y, b_panel):
    """The 2D multicast's block grid: one shared B (batch folded), one block per core on a sub-grid
    (`mcast_2d_orientation`), both operands shared (more than one block per row and per column), and the B re-reads it
    removes clear B_MCAST_MIN_SAVED_BYTES."""
    return (
        A_MCAST
        and B_MCAST
        and batch_groups == 1
        and num_blocks_m > 1
        and num_blocks_n > 1
        and mcast_2d_orientation(num_blocks_m, num_blocks_n, grid_x, grid_y) is not None
        and num_blocks_n * (num_blocks_m - 1) * b_panel >= B_MCAST_MIN_SAVED_BYTES
    )


def mcast_2d_applies(batch_groups, num_blocks_m, num_blocks_n, grid_x, grid_y, a_panel, b_panel, block_bytes=0):
    """The 2D multicast (A along block-rows, B along block-columns) with both panels resident serves a blocking: the 2D
    block grid (`mcast_2d_topology`), both resident panels within their L1 caps and, with the block's own buffers
    (`block_bytes`), within MCAST_2D_L1_BYTES_MAX."""
    return (
        mcast_2d_topology(batch_groups, num_blocks_m, num_blocks_n, grid_x, grid_y, b_panel)
        and a_panel <= A_PANEL_2D_BYTES_MAX
        and b_panel <= B_PANEL_BYTES_MAX
        and a_panel + b_panel + block_bytes <= MCAST_2D_L1_BYTES_MAX
    )


def mcast_2d_stream_plan(bm, bn, kt, out_subblock_h, tile_a, tile_b, tile_out, tile_fp32, bias_tile_bytes):
    """The streamed 2D map's (slice_rows, ring depth) for a bm x bn block, or None when it does not fit L1: the resident
    B panel (whole K, within B_PANEL_STREAM_BYTES_MAX), a ring of `depth` A row slices of whole K (A_STREAM_SLICE_BYTES,
    whole sub-block rows), the output row ring (OUT_STREAM_DEPTH_SLICES slices' rows) and, with a bias (bias_tile_bytes >
    0), one fp32 row chunk and the block's bias tiles, within MCAST_2D_L1_BYTES_MAX. When that is short, the slices
    shrink by one sub-block row at a time (wide blocks: every row-sized buffer is bn wide), then the ring to 2 slots
    (A_STREAM_DEPTH_FIRST; the reverse order otherwise), before the plan is refused."""
    b_panel = kt * bn * tile_b
    if not A_STREAM_2D or b_panel > B_PANEL_STREAM_BYTES_MAX:
        return None
    row_bytes = kt * tile_a
    target_rows = min(bm, out_subblock_h * max(1, A_STREAM_SLICE_BYTES // (out_subblock_h * row_bytes)))
    plans = [
        (depth, slice_rows)
        for depth in range(max(2, A_STREAM_DEPTH), 1, -1)
        for slice_rows in range(target_rows, 0, -out_subblock_h)
    ]
    if not A_STREAM_DEPTH_FIRST:
        plans.sort(key=lambda p: (-p[1], -p[0]))
    for depth, slice_rows in plans:
        fixed = b_panel + OUT_STREAM_DEPTH_SLICES * slice_rows * bn * tile_out
        if bias_tile_bytes:
            fixed += slice_rows * bn * tile_fp32 + bn * bias_tile_bytes
        if fixed + depth * slice_rows * row_bytes <= MCAST_2D_L1_BYTES_MAX:
            return slice_rows, depth
    return None


def mcast_2d_kstream_plan(bm, bn, kt, tile_a, tile_b, tile_out, tile_fp32, bias_tile_bytes, n_subblocks=1):
    """The K-streamed 2D map's (k_chunk_tiles, A ring depth, B ring depth) for a bm x bn block, or None when it does not
    fit: a block within the 1D cap C5 (its fp32 partial is one caller-owned reserve, C3), the partial + output block +
    bias tiles (two blocks' with n_subblocks > 1: the next block's land while this one computes) + both rings of
    windows within MCAST_2D_L1_BYTES_MAX. The window is the widest balanced one up to K_STREAM_WINDOW_TILES_MAX that
    fits (at least one K tile)."""
    if not K_STREAM_2D or bm * bn > OUT_BLOCK_TILES_MAX:
        return None
    bias_depth = BIAS_DEPTH_BLOCKS if n_subblocks > 1 else 1
    fixed = bm * bn * (tile_fp32 + OUT_BLOCK_DEPTH * tile_out) + bias_depth * bn * bias_tile_bytes
    per_k_tile = K_STREAM_A_DEPTH * bm * tile_a + K_STREAM_B_DEPTH * bn * tile_b
    k_cap = min(K_STREAM_WINDOW_TILES_MAX, kt, (MCAST_2D_L1_BYTES_MAX - fixed) // per_k_tile)
    if k_cap < 1:
        return None
    k_chunk_tiles = div_up(kt, div_up(kt, k_cap))
    return k_chunk_tiles, K_STREAM_A_DEPTH, K_STREAM_B_DEPTH


def mcast_2d_chunk_rows(bm, out_subblock_h, num_slices):
    """Most rows of one A row slice (panel_rows_block's chunk) on the 2D map: slices of whole subblock rows, cut as
    a_slice_first_window cuts them (units [s * units / S, (s + 1) * units / S))."""
    units = bm // out_subblock_h
    return max((s + 1) * units // num_slices - s * units // num_slices for s in range(num_slices)) * out_subblock_h


def mcast_2d_a_sender(slice_index, m_block, num_blocks_n, multi_injector):
    """n_block of block-row m_block's A injector of panel slice `slice_index` on the 2D map (plan_mcast_2d)."""
    first = slice_index if multi_injector else 0
    return (first + (m_block if MCAST_2D_DIAGONAL else 0)) % num_blocks_n


def plan_mcast_2d(
    device,
    sub_grid,
    orientation,
    num_blocks_m,
    num_blocks_n,
    num_a_slices,
    num_b_slices,
    a_multi_injector=False,
    a_stream=False,
    b_stream=False,
):
    """The 2D map's channels: A along block-rows (writer, NoC1; groups of num_blocks_n, sender = the n_block-0 core),
    B along block-columns (reader, NoC0; groups of num_blocks_m, sender = the m_block-0 core). With orientation "nm" the
    block-rows are the sub-grid's rows (row-major groups) and the block-columns its columns (column-major groups); "mn"
    swaps the two orders. Flag channels, no handshake: single-use panel slots (see plan_a_mcast). `a_stream` (Refinement
    7c, streamed rows): the A channels are the row ring's slots instead (one per slot), on the reader's NoC0 with a
    readiness handshake (a slot is rewritten every `num_a_slices` slices). `b_stream` (K-streamed panels): the B channels
    are the B window ring's slots, with a readiness handshake too. Returns (A channels, B channels)."""
    row_major, col_major = ttnn.McastCoreOrder.RowMajor, ttnn.McastCoreOrder.ColumnMajor
    a_order, b_order = (row_major, col_major) if orientation == "nm" else (col_major, row_major)

    # Group g (block-row m = g, or block-column n = g) sends from its core (first + g) % group with the diagonal
    # placement (Staggered), from its core `first` otherwise.
    placement = ttnn.McastSenderPlacement.Staggered if MCAST_2D_DIAGONAL else ttnn.McastSenderPlacement.Uniform

    def channels(noc, group_size, order, count, multi_injector, first=0, handshake=False):
        return [
            ttnn.Mcast(
                device,
                ttnn.McastConfig(noc=noc, handshake=handshake, data_ready=ttnn.McastDataReady.Flag),
                sub_grid,
                group_size,
                ttnn.McastFixedSenderConfig(
                    sender_index=((s if multi_injector else 0) + first) % group_size, placement=placement
                ),
                order,
            )
            for s in range(count)
        ]

    b_first = num_blocks_m // 2 if (MCAST_2D_DIAGONAL and MCAST_2D_B_SHIFT) else 0
    a_noc = ttnn.NOC.NOC_0 if a_stream else ttnn.NOC.NOC_1
    return (
        channels(a_noc, num_blocks_n, a_order, num_a_slices, a_multi_injector and not a_stream, handshake=a_stream),
        channels(ttnn.NOC.NOC_0, num_blocks_m, b_order, num_b_slices, False, b_first, handshake=b_stream),
    )


def plan_a_mcast(
    device,
    all_cores,
    assignment,
    num_blocks,
    num_grid_cores,
    num_blocks_n,
    panel_bytes,
    num_slices,
    multi_injector=False,
):
    """The A channels: one ttnn.Mcast group per block-row (`num_blocks_n` consecutive cores in the row-major order
    split_work_to_cores(row_wise=True) assigns block ids in), its first core the injector, and one channel per panel
    slice (`num_slices`, same groups and injector; `multi_injector`: slice s injected by the group's core
    s % num_blocks_n). None -> every core reads its own A (channels absent)."""
    if not a_mcast_applies(num_blocks, num_grid_cores, num_blocks_n, panel_bytes):
        return None
    # The Mcast groups the receivers in (y, x) order; block ids must follow that order for the groups to be
    # block-rows. One block per core, so block_start is the core's rank.
    ranked = sorted(assignment, key=lambda entry: (entry[0].y, entry[0].x))
    if any(block_start != rank for rank, (_, block_start, _) in enumerate(ranked)):
        return None
    try:
        return [
            ttnn.Mcast(
                device,
                # The writer's NoC1: the reader's NoC0 carries most of the grid's B read responses (measured: a 64 KiB
                # panel multicast took 2.3 us there). Single-use panel slots: no readiness handshake, and each slice
                # goes in one send on its own channel, so a Flag data-ready is enough (no write / atomic barrier per
                # send, unlike a Counter channel: per-window Counter sends measured prefill 22.3 -> 29.3 us).
                ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=False, data_ready=ttnn.McastDataReady.Flag),
                all_cores,
                num_blocks_n,
                ttnn.McastFixedSenderConfig(sender_index=(s % num_blocks_n) if multi_injector else 0),
                ttnn.McastCoreOrder.RowMajor,
            )
            for s in range(num_slices)
        ]
    except RuntimeError:
        # A group spanning more multicast rectangles than the helper supports: fall back to per-core A reads.
        return None


def choose_output_blocking(
    tensor_m_tiles,
    tensor_n_tiles,
    tensor_k_tiles,
    batch_groups,
    num_grid_cores,
    fits=lambda bm, bn: True,
    tile_cost=None,
    a_panel=None,
    dram_tile_bytes=None,
    mcast_2d=None,
):
    """Exact block-size selection (op_design.md → Work Distribution), over the blocks `fits` admits
    (always within the C5 bound bm*bn <= OUT_BLOCK_TILES_MAX).

    Default (bf16, DRAM-bound): full grid first (fewest waves), then the busiest core's output tiles, then DRAM
    tile crossings, then squareness, then the wider block. With `tile_cost(bm, bn)` (fp32 SFPU engine,
    compute-bound: per tile product of the costliest block, by the kernel the block selects and its valid rows,
    `fp32_tile_us`): the busiest core's compute (output tiles x per-tile cost) first, then waves.
    With `a_panel(bm, bn)` (A panel bytes), a candidate the A multicast serves (`a_mcast_applies`) reads each A
    row-panel from DRAM once, so the DRAM term favours tall blocks (fewer block-rows re-reading B).
    With `dram_tile_bytes` (bf16 without split-K, DRAM_AWARE_BLOCKING; lamps L2 / L9): the default pick is replaced by
    the block with the lowest estimated time (`blocking_cost_ns`) when that is a clear win (see DRAM_AWARE_*).
    With `mcast_2d(bm, bn)` (Refinement 7b / 7c): a candidate the 2D multicast serves reads B from DRAM once and A
    mcast_2d(bm, bn) times (0: not served).
    """
    best_key = None
    best = None
    priced = dram_tile_bytes is not None and tile_cost is None
    output_tiles = batch_groups * tensor_m_tiles * tensor_n_tiles
    cost_ns = {}  # (bm, bn) -> blocking_cost_ns, when priced
    best_cost_key = None
    best_cost = None
    block_cap = OUT_BLOCK_2D_TILES_MAX if mcast_2d is not None else OUT_BLOCK_TILES_MAX
    candidates = [
        (bm, bn)
        for bm in range(1, min(tensor_m_tiles, block_cap) + 1)
        for bn in range(1, min(tensor_n_tiles, block_cap // bm) + 1)
    ]
    if mcast_2d is not None:
        # The streamed 2D map (Refinement 7c) has no output-block cap (rows stream through a ring): its blocks above the
        # cap, one per block grid of at most one block per core (each axis within MCAST_2D_GRID_DIM_MAX).
        extra = set()
        for gm in range(1, min(tensor_m_tiles, MCAST_2D_GRID_DIM_MAX) + 1):
            for gn in range(1, min(tensor_n_tiles, MCAST_2D_GRID_DIM_MAX, num_grid_cores // gm) + 1):
                bm, bn = div_up(tensor_m_tiles, gm), div_up(tensor_n_tiles, gn)
                if bm * bn > block_cap:
                    extra.add((bm, bn))
        candidates.extend(sorted(extra))
    for bm, bn in candidates:
        # Above the 1D cap C5 only the 2D map's blocks (no fp32 block accumulator: packed chunk by chunk).
        if bm * bn > OUT_BLOCK_TILES_MAX and not mcast_2d(bm, bn):
            continue
        if bm * bn <= OUT_BLOCK_TILES_MAX and not fits(bm, bn):
            continue
        num_blocks_m = div_up(tensor_m_tiles, bm)
        num_blocks_n = div_up(tensor_n_tiles, bn)
        num_blocks = batch_groups * num_blocks_m * num_blocks_n
        # mcast_2d: how many times A crosses DRAM on the 2D map (0: the map does not serve the block), which is also
        # its blocks per core (one, or S on the K-streamed map's wide N): its waves.
        both_shared = mcast_2d(bm, bn) if mcast_2d is not None else 0
        waves = both_shared if both_shared else div_up(num_blocks, num_grid_cores)
        busiest = waves * bm * bn
        a_shared = both_shared or (
            a_panel is not None and a_mcast_applies(num_blocks, num_grid_cores, num_blocks_n, a_panel(bm, bn))
        )
        a_crossings = both_shared if both_shared else (1 if a_shared else num_blocks_n)
        b_crossings = 1 if both_shared else num_blocks_m
        dram_tiles = batch_groups * (
            a_crossings * tensor_m_tiles * tensor_k_tiles + b_crossings * tensor_k_tiles * tensor_n_tiles
        )
        if tile_cost is None:
            key = (waves, busiest, dram_tiles, abs(bm - bn), -bn)
        else:
            key = (busiest * tile_cost(bm, bn), waves, dram_tiles, abs(bm - bn), -bn)
        if best_key is None or key < best_key:
            best_key = key
            best = (bm, bn)
        if priced:
            cost_ns[(bm, bn)] = blocking_cost_ns(
                busiest, tensor_k_tiles, dram_tiles + output_tiles, dram_tile_bytes
            )
            cost_key = (cost_ns[(bm, bn)],) + key
            if best_cost_key is None or cost_key < best_cost_key:
                best_cost_key = cost_key
                best_cost = (bm, bn)
    if priced and best_cost != best:
        default_ns = cost_ns[best]
        if default_ns >= DRAM_AWARE_MIN_NS and default_ns >= DRAM_AWARE_MIN_GAIN * cost_ns[best_cost]:
            return best_cost
    return best


def block_compute_ns(block_tiles, tensor_k_tiles, math_fidelity):
    """Modelled bf16 matmul time of one block: its tile products at BLOCKING_TILE_PRODUCT_NS (HiFi4), scaled by the
    fidelity's phases."""
    phases = MATH_FIDELITY_PHASES.get(str(math_fidelity).split(".")[-1], 4)
    return block_tiles * tensor_k_tiles * BLOCKING_TILE_PRODUCT_NS * phases / 4


def blocking_cost_ns(busiest_tiles, tensor_k_tiles, dram_crossing_tiles, tile_bytes):
    """Estimated device time of a bf16 blocking (lamps L2 / L9): the busiest core's tile products plus every DRAM
    crossing (A and B with their re-reads, and C) at the grid's aggregate rate, added (fitted: compute and the DRAM
    stream overlap poorly at these blockings)."""
    return (
        busiest_tiles * tensor_k_tiles * BLOCKING_TILE_PRODUCT_NS
        + dram_crossing_tiles * tile_bytes / BLOCKING_DRAM_BYTES_PER_NS
    )


def fp32_tile_us(geometry, bm, bn):
    """Modelled us per tile product of the costliest bm x bn block of the fp32 engine (the block with the most valid A
    rows; bn selects the SFPU kernel): the valid-row share of FP32_SFPU_TILE_COST[bn] plus FP32_TILE_FIXED_US for the
    rest — exactly FP32_SFPU_TILE_COST[bn] when every row is valid."""
    row_share = geometry.max_block_rows(bm) / (bm * TILE)
    return FP32_SFPU_TILE_COST[bn] * row_share + FP32_TILE_FIXED_US * (1.0 - row_share)


@lru_cache(maxsize=None)
def combine_tree(num_k_slices, fan_in):
    """Combine tree over a block's K slices: per level, groups of `fan_in` consecutive nodes, the group's LAST node its
    head (at level 0 the last slice is the shortest one); heads form the next level. fan_in >= num_k_slices is the flat
    combine (the last slice folds all others, in K-slice order: the bfloat16 split-K combine). Children always precede
    their parent, and a node folds its children in the order listed (lower levels first, then K-slice order): a fixed,
    deterministic summation order.

    Returns (parent, slot, children), indexed by K slice: parent slice (None at the root), the slot of the slice in its
    parent's gather buffer, and the tuple of child slices."""
    parent = [None] * num_k_slices
    slot = [0] * num_k_slices
    children = [[] for _ in range(num_k_slices)]
    level = list(range(num_k_slices))
    while len(level) > 1:
        heads = []
        for i in range(0, len(level), fan_in):
            group = level[i : i + fan_in]
            head = group[-1]
            for child in group[:-1]:
                parent[child] = head
                slot[child] = len(children[head])
                children[head].append(child)
            heads.append(head)
        level = heads
    return tuple(parent), tuple(slot), tuple(tuple(c) for c in children)


def fp32_split_us(num_k_slices, fan_in, k_slice_tiles, tensor_k_tiles, block_tiles, block_ktile_us):
    """Modelled finish time of one block's split-K pipeline (fp32 engine): each slice's SFPU work (its K tiles x
    block_ktile_us, us per K tile of the block), then per tree node: its children's partials land (slowest child + FP32_HOP_US + the node's NoC
    ingress of the gathered bytes), it folds them at FP32_FOLD_US per fp32 tile, and the root packs + stores."""
    _, _, children = combine_tree(num_k_slices, fan_in)
    partial_bytes = block_tiles * TILE * TILE * 4
    finish = [0.0] * num_k_slices
    for s in range(num_k_slices):  # children precede their parent
        tiles = k_slice_tiles if s < num_k_slices - 1 else tensor_k_tiles - (num_k_slices - 1) * k_slice_tiles
        t = tiles * block_ktile_us
        if children[s]:
            n = len(children[s])
            landed = max(finish[c] for c in children[s]) + FP32_HOP_US + n * partial_bytes / FP32_INCAST_BYTES_PER_US
            t = max(t, landed) + n * block_tiles * FP32_FOLD_US
        finish[s] = t
    return finish[-1] + FP32_PACK_STORE_US


def stream_k_runs(num_units, num_grid_cores):
    """Contiguous unit runs per core of a stream-K plan, in the order split_work_to_cores(row_wise=True) assigns them:
    the first num_units % G cores take one unit more. [(unit_start, num_units_this_core)]."""
    base, extra = divmod(num_units, num_grid_cores)
    runs, start = [], 0
    for c in range(min(num_grid_cores, num_units)):
        n = base + (1 if c < extra else 0)
        runs.append((start, n))
        start += n
    return runs


def stream_k_segments(unit_start, num_units, kt):
    """A stream-K core's run of (block, K tile) units cut at block boundaries: [(block, k_begin, k_end)], in run order.
    Only the first segment can start past k = 0 (a block's K tail: sent to the block's root), only the last can end
    before Kt (a block's K head: the block's root, it gathers the other pieces); every other segment is a whole block.
    """
    segs, u, end = [], unit_start, unit_start + num_units
    while u < end:
        b = u // kt
        hi = min(end, (b + 1) * kt)
        segs.append((b, u - b * kt, hi - b * kt))
        u = hi
    return segs


def stream_k_pieces(runs, kt):
    """block -> [(k_begin, k_end, core_rank, segment_index)] sorted by k_begin (the k_begin = 0 piece is the root)."""
    pieces = {}
    for rank, (start, n) in enumerate(runs):
        for i, (b, k0, k1) in enumerate(stream_k_segments(start, n, kt)):
            pieces.setdefault(b, []).append((k0, k1, rank, i))
    for ps in pieces.values():
        ps.sort()
    return pieces


def fp32_stream_k_us(num_blocks, kt, num_grid_cores, block_tiles, block_ktile_us):
    """Modelled finish of a stream-K plan (fp32 engine): every core runs its segments back to back (its units x
    block_ktile_us, plus FP32_SEGMENT_US per extra segment: restore + pack + pipeline refill); a block cut into pieces
    finishes on its root (the k = 0 piece, always its core's last segment) once the other pieces' partials landed
    (latest + FP32_HOP_US + the ingress) and were folded (FP32_FOLD_US per fp32 tile); then pack + store.
    Returns (finish_us, busiest_units, max_children)."""
    runs = stream_k_runs(num_blocks * kt, num_grid_cores)
    seg_end = {}  # (rank, segment index) -> end time
    finish = []
    for rank, (start, n) in enumerate(runs):
        t = 0.0
        for i, (_, k0, k1) in enumerate(stream_k_segments(start, n, kt)):
            t += (k1 - k0) * block_ktile_us + (FP32_SEGMENT_US if i > 0 else 0.0)
            seg_end[(rank, i)] = t
        finish.append(t)
    partial_bytes = block_tiles * TILE * TILE * 4
    max_children = 0
    for ps in stream_k_pieces(runs, kt).values():
        if len(ps) < 2:
            continue
        (_, _, root, root_seg), children = ps[0], ps[1:]
        n = len(children)
        max_children = max(max_children, n)
        landed = (
            max(seg_end[(c, s)] for _, _, c, s in children) + FP32_HOP_US + n * partial_bytes / FP32_INCAST_BYTES_PER_US
        )
        finish[root] = max(finish[root], max(seg_end[(root, root_seg)], landed) + n * block_tiles * FP32_FOLD_US)
    return max(finish) + FP32_STREAM_K_STARTUP_US + FP32_PACK_STORE_US, max(n for _, n in runs), max_children


def fp32_dram_us(geometry, bm, bn, a_shared, tile_bytes):
    """DRAM floor of an fp32 plan: every crossing (A once per n-block unless the A multicast shares it, B once per
    m-block, C once) at FP32_DRAM_BYTES_PER_US."""
    num_blocks_m = div_up(geometry.group_m_tiles, bm)
    num_blocks_n = div_up(geometry.tensor_n_tiles, bn)
    kt = geometry.tensor_k_tiles
    a_tiles = geometry.group_m_tiles * kt * (1 if a_shared else num_blocks_n)
    b_tiles = num_blocks_m * kt * geometry.tensor_n_tiles
    c_tiles = geometry.group_m_tiles * geometry.tensor_n_tiles
    return geometry.batch_groups * (a_tiles + b_tiles + c_tiles) * tile_bytes / FP32_DRAM_BYTES_PER_US


def fp32_plan_us(compute_us, core_b_tiles, dram_us, a_shared):
    """Modelled device time of an fp32 plan: its compute critical path (after the A multicast's serial hop when the
    multicast serves the plan), floored by the busiest core's B stream and by the plan's DRAM traffic (the B stream
    starts while the A panel is still on its way)."""
    return max(compute_us + (FP32_A_MCAST_US if a_shared else 0.0), core_b_tiles * FP32_STREAM_TILE_US, dram_us)


def choose_fp32_plan(geometry, num_grid_cores, dest_tiles, unsplit_block, a_shared, tile_bytes):
    """(bm, bn, Gk, k_slice_tiles, fan_in, stream_k) of the float32 engine (stream_k: Gk / fan_in are 0, the plan is a
    stream-K plan, `fp32_stream_k_us`): the unsplit pick (`unsplit_block`, Gk = 1, whole K)
    unless a blocking with Gk >= 2 K slices per block (one (block, slice) unit per core) and a combine-tree fan-in is
    modelled FP32_SPLIT_MIN_GAIN x faster. Both are priced the same way (`fp32_plan_us`): the busiest core's SFPU work by
    valid rows (`fp32_tile_us`; split: `fp32_split_us`), floored by its B stream and the plan's DRAM traffic
    (`fp32_dram_us`; `a_shared(bm, bn, num_units, core_k_tiles)`: whether the A multicast serves the plan). Among
    equally priced splits (stream- or DRAM-bound), the shorter compute path, then the shorter per-core B stream wins."""
    kt, mt, nt, groups = geometry.tensor_k_tiles, geometry.group_m_tiles, geometry.tensor_n_tiles, geometry.batch_groups

    def blocks(bm, bn):
        return groups * div_up(mt, bm) * div_up(nt, bn)

    bm0, bn0 = unsplit_block
    nb0 = blocks(bm0, bn0)
    waves0 = div_up(nb0, num_grid_cores)
    shared0 = a_shared(bm0, bn0, nb0, kt)
    unsplit_us = fp32_plan_us(
        waves0 * bm0 * bn0 * kt * fp32_tile_us(geometry, bm0, bn0),
        waves0 * kt * bn0,
        fp32_dram_us(geometry, bm0, bn0, shared0, tile_bytes),
        shared0,
    )
    best = None
    for bm in range(1, mt + 1):
        for bn in range(1, nt + 1):
            if not block_fits(REGIME_FP32_SFPU_RANK1, bm, bn, dest_tiles):
                continue
            nb = blocks(bm, bn)
            if 2 * nb > num_grid_cores:
                continue
            block_us = bm * bn * fp32_tile_us(geometry, bm, bn)
            seen = set()
            # K slices of any length down to one K tile (one fp32 K tile is up to FP32_SFPU_TILE_COST us per block tile)
            for gk_try in range(2, min(num_grid_cores // nb, kt) + 1):
                slice_tiles = div_up(kt, gk_try)
                gk = div_up(kt, slice_tiles)
                if gk < 2 or gk in seen:
                    continue
                seen.add(gk)
                shared = a_shared(bm, bn, nb * gk, slice_tiles)
                dram_us = fp32_dram_us(geometry, bm, bn, shared, tile_bytes)
                for fan_in in [gk] + [f for f in range(2, FP32_FAN_IN_MAX + 1) if f < gk]:
                    if max(len(c) for c in combine_tree(gk, fan_in)[2]) * bm * bn > FP32_GATHER_TILES_MAX:
                        continue
                    compute = fp32_split_us(gk, fan_in, slice_tiles, kt, bm * bn, block_us)
                    cost = fp32_plan_us(compute, slice_tiles * bn, dram_us, shared)
                    key = (cost, compute, slice_tiles * bn, abs(bm - bn), -bn, fan_in)
                    if best is None or key < best[0]:
                        best = (key, (bm, bn, gk, slice_tiles, fan_in, False))
    # Stream-K: every (block, K tile) unit of the output over the whole grid in contiguous runs (no A multicast:
    # a core's run can span two block-rows; every core reads its own A).
    for bm in range(1, mt + 1):
        for bn in range(1, nt + 1):
            if not block_fits(REGIME_FP32_SFPU_RANK1, bm, bn, dest_tiles):
                continue
            nb = blocks(bm, bn)
            if nb * kt < num_grid_cores or div_up(nb * kt, num_grid_cores) >= kt * div_up(nb, num_grid_cores):
                continue  # stream-K needs one unit per core, and must shorten the busiest core's run
            compute, busiest, max_children = fp32_stream_k_us(
                nb, kt, num_grid_cores, bm * bn, bm * bn * fp32_tile_us(geometry, bm, bn)
            )
            if max_children * bm * bn > FP32_GATHER_TILES_MAX:
                continue
            dram_us = fp32_dram_us(geometry, bm, bn, False, tile_bytes)
            cost = fp32_plan_us(compute, busiest * bn, dram_us, False)
            # ties go to the split / unsplit plans (fitted on measured points)
            key = (cost, compute, busiest * bn, abs(bm - bn), -bn, FP32_FAN_IN_MAX + 1)
            if best is None or key < best[0]:
                best = (key, (bm, bn, 0, kt, 0, True))
    if best is not None and best[0][0] * FP32_SPLIT_MIN_GAIN < unsplit_us:
        return best[1]
    return bm0, bn0, 1, kt, 1, False


def choose_k_chunking(core_k_tiles, bm, bn, tile_a, tile_b, k_chunk_max=None):
    """K streaming window (mechanism caps C4/C6): balanced windows no larger than the cap (`k_chunk_max`:
    K_CHUNK_TILES_MAX when None; float32 plans pass fp32_k_chunk_max).

    Returns (k_chunk_tiles, num_k_chunks, last_k_chunk_tiles).
    """
    window_bytes_per_k_tile = A_CHUNK_DEPTH * bm * tile_a + B_CHUNK_DEPTH * bn * tile_b
    k_chunk_max = K_CHUNK_TILES_MAX if k_chunk_max is None else k_chunk_max
    k_chunk_cap = max(1, min(k_chunk_max, STREAM_BYTES_MAX // window_bytes_per_k_tile))
    num_k_chunks = div_up(core_k_tiles, k_chunk_cap)
    k_chunk_tiles = div_up(core_k_tiles, num_k_chunks)
    _, last_k_chunk_tiles = k_windows(core_k_tiles, k_chunk_tiles)
    return k_chunk_tiles, num_k_chunks, last_k_chunk_tiles


def k_windows(core_k_tiles, k_chunk_tiles):
    """A core's K range in windows of k_chunk_tiles: (num_k_chunks, last_k_chunk_tiles). Per core, because the last
    split-K slice can be shorter than the slice the window size was chosen for."""
    num_k_chunks = div_up(core_k_tiles, k_chunk_tiles)
    return num_k_chunks, core_k_tiles - (num_k_chunks - 1) * k_chunk_tiles


def choose_subblock(bm, bn, dest_tiles):
    """Matmul output subblock (mechanism cap C1): h | bm, w | bn, h*w <= dest_tiles, max h*w, tie -> larger w."""
    best = (1, 1)
    for h in range(1, bm + 1):
        if bm % h:
            continue
        for w in range(1, bn + 1):
            if bn % w or h * w > dest_tiles:
                continue
            if (h * w, w) > (best[0] * best[1], best[1]):
                best = (h, w)
    return best


@dataclass(frozen=True)
class MatmulGeometry:
    """Tile-scope extents of one call (op_design.md → Blocking Model → Axes)."""

    batch: int  # product of A's leading dims
    m_tiles_per_image: int  # ceil(M / 32), per image
    tensor_k_tiles: int  # ceil(K / 32)
    k_pad_valid: int  # K % 32: valid K positions of K tile Kt-1 (0 when K is tile-aligned -> no zero-fill)
    tensor_n_tiles: int  # ceil(N / 32)
    fold_batch: bool  # shared B: batch folded into M (mechanism cap C8)
    m_rows_last: int = TILE  # valid rows of an image's last M tile: M % 32, or 32 when M is tile-aligned

    @property
    def batch_groups(self):
        return 1 if self.fold_batch else self.batch

    @property
    def group_m_tiles(self):
        """M tiles of one batch group (the whole folded M when B is shared)."""
        return self.batch * self.m_tiles_per_image if self.fold_batch else self.m_tiles_per_image

    @property
    def a_batch_stride_tiles(self):
        return self.group_m_tiles * self.tensor_k_tiles

    @property
    def b_batch_stride_tiles(self):
        return 0 if self.fold_batch else self.tensor_k_tiles * self.tensor_n_tiles

    @property
    def c_batch_stride_tiles(self):
        return self.group_m_tiles * self.tensor_n_tiles

    def m_tile_rows(self, m):
        """Valid rows of M tile m of a batch group (as the fp32 compute kernel derives them): 0 past the group, M % 32
        on an image's last M tile, else 32."""
        if m >= self.group_m_tiles:
            return 0
        return self.m_rows_last if m % self.m_tiles_per_image == self.m_tiles_per_image - 1 else TILE

    def max_block_rows(self, bm):
        """Most valid A rows any bm-tile M block holds. Block starts repeat their phase within an image every
        Mt / gcd(bm, Mt) blocks, so those blocks plus the (ragged) last one cover every distinct block."""
        num_blocks_m = div_up(self.group_m_tiles, bm)
        period = self.m_tiles_per_image // gcd(bm, self.m_tiles_per_image)
        candidates = set(range(min(num_blocks_m, period + 1))) | {num_blocks_m - 1}
        return max(sum(self.m_tile_rows(mb * bm + i) for i in range(bm)) for mb in candidates)


def _full_sync(regime, compute_config):
    """DEST sync mode of the compute kernel: the caller's on the bf16 path, FP32_SFPU_FULL_SYNC on the fp32 path."""
    return FP32_SFPU_FULL_SYNC if regime == REGIME_FP32_SFPU_RANK1 else bool(compute_config.dst_full_sync_en)


def _dest_tiles(full_sync):
    return DEST_TILES_FP32_FULL_SYNC if full_sync else DEST_TILES_FP32_HALF_SYNC


def _block_assignment(grid_size, num_units):
    """Contiguous runs of work-unit ids per core: [(core, unit_start, num_units_this_core)]. A unit is an output block
    (unsplit) or one K slice of one (split-K: exactly one unit per core)."""
    _, all_cores, core_group_1, core_group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(
        grid_size, num_units, row_wise=True
    )
    assignment = []
    unit_start = 0
    for group, per_core in ((core_group_1, per_core_1), (core_group_2, per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            assignment.append((core, unit_start, per_core))
            unit_start += per_core
    assert unit_start == num_units, f"aten_mm: work split covered {unit_start} of {num_units} units"
    return all_cores, assignment


def split_k_unit(unit, num_blocks_n, num_k_slices):
    """Split-K unit id -> (block_id, k_slice). Units run n_block fastest, then the K slice, then the block-row
    (batch_group, m_block): the num_blocks_n consecutive units of one (block-row, K slice) need the same A K-slice
    panel, so the A multicast's runs of num_blocks_n cores still group cores that share their A."""
    n_block = unit % num_blocks_n
    k_slice = (unit // num_blocks_n) % num_k_slices
    block_row = unit // (num_blocks_n * num_k_slices)
    return block_row * num_blocks_n + n_block, k_slice


def split_k_unit_id(block_id, k_slice, num_blocks_n, num_k_slices):
    """The unit of K slice `k_slice` of block `block_id` (inverse of split_k_unit)."""
    block_row, n_block = divmod(block_id, num_blocks_n)
    return (block_row * num_k_slices + k_slice) * num_blocks_n + n_block


def _cb(index, dtype, page_size, num_pages, core_ranges, alias_indices=()):
    """One CB allocation; `alias_indices` name further CB ids over the same bytes (same format and page size, so
    every id's FIFO advances in lockstep with the others)."""
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=page_size)
            for i in (index, *alias_indices)
        ],
    )


def create_program_descriptor(
    a, b, out, geometry: MatmulGeometry, *, transpose_a, transpose_b, compute_config, bias=None
):
    """Build the single ProgramDescriptor for one aten_mm call (`bf16_out2d_dram` / `bf16_out2d_mcast`,
    `bf16_splitk_combine` or `fp32_sfpu_rank1`). `bias`: None, or the (N,) / (1, N) row bias (Refinement 7), added to
    the fp32 accumulator once per output block by the core that finishes the block."""
    has_bias = bias is not None
    device = a.device()
    grid_size = device.compute_with_storage_grid_size()
    num_grid_cores = grid_size.x * grid_size.y

    regime = select_regime(a.dtype, geometry, num_grid_cores)
    fp32_regime = regime == REGIME_FP32_SFPU_RANK1
    # transpose_a: the dataflow lands STORED A tiles; bf16 transposes them in L1 (through the cb_a_stored alias: per
    # window on every core, or once per slice on the A multicast's injector), the float32 engine reads them transposed.
    transpose_a_in_l1 = bool(transpose_a) and not fp32_regime

    tile_a = a.buffer_page_size()
    tile_b = b.buffer_page_size()
    tile_out = out.buffer_page_size()
    tile_fp32 = ttnn.tile_size(ttnn.float32)
    full_sync = _full_sync(regime, compute_config)
    dest_tiles = _dest_tiles(full_sync)

    def mcast_2d_resident_fits(bm_, bn_):
        """Whether the 2D multicast with resident panels serves a bf16 blocking (`mcast_2d_applies` on its whole-K
        panels: one K window, its output block, one row chunk of fp32 partial and the bias tiles)."""
        if bm_ * bn_ > OUT_BLOCK_2D_TILES_MAX:
            return False
        kt = geometry.tensor_k_tiles
        h_, _ = choose_subblock(bm_, bn_, dest_tiles)
        chunk_rows = mcast_2d_chunk_rows(bm_, h_, a_mcast_slices(bm_ // h_, bm_ * kt * tile_a, A_MCAST_2D_SLICES_MAX))
        return mcast_2d_applies(
            geometry.batch_groups,
            div_up(geometry.group_m_tiles, bm_),
            div_up(geometry.tensor_n_tiles, bn_),
            grid_size.x,
            grid_size.y,
            bm_ * kt * tile_a,
            kt * bn_ * tile_b,
            OUT_BLOCK_DEPTH * bm_ * bn_ * tile_out
            + chunk_rows * bn_ * tile_fp32
            + (BIAS_DEPTH_BLOCKS * bn_ * bias.buffer_page_size() if has_bias else 0),
        )

    def mcast_2d_stream(bm_, bn_):
        """The streamed 2D map's (slice_rows, ring depth) for a bf16 blocking whose resident panels do not fit
        (Refinement 7c), or None. Not with bfloat16 transpose_a: its A slices would need a transpose on every core (the
        resident map's injector-side transpose_a_slice has no ring)."""
        if transpose_a_in_l1:
            return None
        kt = geometry.tensor_k_tiles
        if not mcast_2d_topology(
            geometry.batch_groups,
            div_up(geometry.group_m_tiles, bm_),
            div_up(geometry.tensor_n_tiles, bn_),
            grid_size.x,
            grid_size.y,
            kt * bn_ * tile_b,
        ):
            return None
        h_, _ = choose_subblock(bm_, bn_, dest_tiles)
        return mcast_2d_stream_plan(
            bm_, bn_, kt, h_, tile_a, tile_b, tile_out, tile_fp32, bias.buffer_page_size() if has_bias else 0
        )

    def mcast_2d_kstream(bm_, bn_):
        """The K-streamed 2D map's (k_chunk_tiles, A ring depth, B ring depth, blocks per core S) for a bf16 blocking
        (Refinement 7c), or None: the 2D grid of cores (num_blocks_m x num_blocks_n / S; B's re-reads priced on its
        whole-K panel, as the other maps) for the smallest S that divides num_blocks_n and places it, and the rings
        within L1."""
        kt = geometry.tensor_k_tiles
        num_blocks_m_ = div_up(geometry.group_m_tiles, bm_)
        num_blocks_n_ = div_up(geometry.tensor_n_tiles, bn_)
        for s_ in range(1, min(K_STREAM_N_SUBBLOCKS_MAX, num_blocks_n_) + 1):
            if num_blocks_n_ % s_ or not mcast_2d_topology(
                geometry.batch_groups, num_blocks_m_, num_blocks_n_ // s_, grid_size.x, grid_size.y, kt * bn_ * tile_b
            ):
                continue
            plan = mcast_2d_kstream_plan(
                bm_, bn_, kt, tile_a, tile_b, tile_out, tile_fp32, bias.buffer_page_size() if has_bias else 0, s_
            )
            return None if plan is None else plan + (s_,)
        return None

    def mcast_2d_fits(bm_, bn_):
        """How the 2D multicast serves a bf16 blocking — resident panels (Refinement 7b), streamed rows or K-streamed
        panels (7c) — as the times A crosses DRAM (1; S with S blocks per core on the K-streamed map), 0 when it does
        not."""
        if mcast_2d_resident_fits(bm_, bn_) or mcast_2d_stream(bm_, bn_) is not None:
            return 1
        kplan = mcast_2d_kstream(bm_, bn_)
        return 0 if kplan is None else kplan[3]

    # ---- Output blocking (bm, bn) and the block grid ----
    bm, bn = choose_output_blocking(
        geometry.group_m_tiles,
        geometry.tensor_n_tiles,
        geometry.tensor_k_tiles,
        geometry.batch_groups,
        num_grid_cores,
        lambda bm_, bn_: block_fits(regime, bm_, bn_, dest_tiles),
        (lambda bm_, bn_: fp32_tile_us(geometry, bm_, bn_)) if fp32_regime else None,
        # positional (all of them): tests force the blocking with `lambda *args`
        lambda bm_, bn_: a_panel_bytes(bm_, geometry.tensor_k_tiles, bn_, tile_a, tile_b),
        # dram_tile_bytes: priced (lamps L2 / L9) on the bf16 output split only; split-K fills the grid along K instead.
        tile_a if DRAM_AWARE_BLOCKING and regime == REGIME_BF16_OUT2D_DRAM else None,
        # 2D multicast (Refinement 7b): bf16 output split only (the float32 engine and split-K keep the 1D channel).
        mcast_2d_fits if regime == REGIME_BF16_OUT2D_DRAM else None,
    )

    # ---- K split: Gk K slices per block, one unit (block, K slice) per core, combined along a tree ----
    def a_shared(bm_, bn_, num_units_, core_k_tiles_, k_chunk_max_):
        """Whether the A multicast serves a plan (a_mcast_applies on its unit count and A K-panel)."""
        panel = a_panel_bytes(bm_, core_k_tiles_, bn_, tile_a, tile_b, k_chunk_max_)
        return a_mcast_applies(num_units_, num_grid_cores, div_up(geometry.tensor_n_tiles, bn_), panel)

    num_k_slices, k_slice_tiles, fan_in, stream_k = 1, geometry.tensor_k_tiles, 1, False
    if fp32_regime:
        # fp32_split_k: blocking and K split chosen jointly (the unsplit pick above is the Gk = 1 candidate).
        bm, bn, num_k_slices, k_slice_tiles, fan_in, stream_k = choose_fp32_plan(
            geometry,
            num_grid_cores,
            dest_tiles,
            (bm, bn),
            lambda bm_, bn_, units_, core_k_tiles_: a_shared(
                bm_,
                bn_,
                units_,
                core_k_tiles_,
                fp32_k_chunk_max(bn_, core_k_tiles_ < geometry.tensor_k_tiles, transpose_b),
            ),
            tile_a,
        )
    # fp32_row_split: row slabs instead (one slab per core, accumulators folded to 1 x bn) when modelled faster than
    # choose_fp32_plan's pick (unsplit, split-K or stream-K).
    slab_bounds_by_m_block = None
    if fp32_regime:
        row_split = choose_fp32_row_split(
            geometry,
            num_grid_cores,
            dest_tiles,
            (bm, bn, num_k_slices, k_slice_tiles, fan_in, stream_k),
            lambda bm_, bn_, units_, core_k_tiles_: a_shared(
                bm_,
                bn_,
                units_,
                core_k_tiles_,
                fp32_k_chunk_max(bn_, core_k_tiles_ < geometry.tensor_k_tiles, transpose_b),
            ),
            tile_a,
            transpose_b,
        )
        if row_split is not None:
            bm, bn, slab_bounds_by_m_block = row_split
            num_k_slices, k_slice_tiles, fan_in, stream_k = 1, geometry.tensor_k_tiles, 1, False
    num_row_slabs = len(slab_bounds_by_m_block[0]) - 1 if slab_bounds_by_m_block else 1
    num_blocks_m = div_up(geometry.group_m_tiles, bm)
    num_blocks_n = div_up(geometry.tensor_n_tiles, bn)
    num_blocks = geometry.batch_groups * num_blocks_m * num_blocks_n
    block_tiles = bm * bn
    # The packed output block: bm x bn tiles, or the slab's folded 1 x bn accumulators.
    out_block_tiles = bn if num_row_slabs > 1 else block_tiles
    if regime == REGIME_BF16_SPLITK_COMBINE:
        # bf16_splitk_combine: as many slices as the grid holds, flat combine (the last slice folds all others).
        num_k_slices, k_slice_tiles = choose_k_split(geometry.tensor_k_tiles, num_blocks, num_grid_cores, block_tiles)
        fan_in = num_k_slices
    if stream_k:
        # fp32_stream_k: (block, K tile) units in contiguous runs over the whole grid; a block's pieces combine on
        # the core holding its K head (k = 0). num_k_slices (CT) = the most pieces any block has (>= 2: it only
        # switches the kernels' split machinery on).
        num_units = num_blocks * geometry.tensor_k_tiles
        sk_pieces = stream_k_pieces(stream_k_runs(num_units, num_grid_cores), geometry.tensor_k_tiles)
        num_k_slices = max(2, max(len(ps) for ps in sk_pieces.values()))
        max_children = max(1, max(len(ps) - 1 for ps in sk_pieces.values()))
    else:
        num_units = num_blocks * num_k_slices * num_row_slabs
        tree_parent, tree_slot, tree_children = combine_tree(num_k_slices, fan_in)
        max_children = max(len(c) for c in tree_children)

    # ---- 2D multicast map (Refinement 7b): block (m, n) on core (n, m) (or (m, n)) of a sub-grid ----
    mcast_2d_served = regime == REGIME_BF16_OUT2D_DRAM and mcast_2d_fits(bm, bn) > 0
    mcast_2d = mcast_2d_orientation(num_blocks_m, num_blocks_n, grid_size.x, grid_size.y) if mcast_2d_served else None
    # Streamed rows (Refinement 7c): the whole-K A panel does not fit, so A streams through a ring of row slices
    # (a_stream_slice_rows rows each, a_stream_depth slots) and B alone stays resident.
    # K-streamed panels (Refinement 7c) when not even B's whole-K panel fits: both operands in K windows of
    # kstream_k_chunk_tiles through rings of a_stream_depth / b_stream_depth slots, the 1D compute's K accumulation.
    # With n_subblocks > 1 (K-streamed only) each core runs that many consecutive blocks of its block-row.
    a_stream_slice_rows, a_stream_depth, b_stream_depth, kstream_k_chunk_tiles, n_subblocks = 0, 0, 0, 0, 1
    if mcast_2d_served and not mcast_2d_resident_fits(bm, bn):
        row_plan = mcast_2d_stream(bm, bn)
        if row_plan is not None:
            a_stream_slice_rows, a_stream_depth = row_plan
        else:
            kstream_k_chunk_tiles, a_stream_depth, b_stream_depth, n_subblocks = mcast_2d_kstream(bm, bn)
            mcast_2d = mcast_2d_orientation(num_blocks_m, num_blocks_n // n_subblocks, grid_size.x, grid_size.y)

    # ---- K streaming windows: sized for the (largest) K slice; each core's window count is its own (RT) ----
    # Stream-K runs are long (a core's units ~ the unsplit run): the unsplit window rule. The 2D map's panels are
    # resident whole-K: one window (the A panel travels in row slices instead, a_slice_unit_rows).
    k_chunk_max = fp32_k_chunk_max(bn, num_k_slices > 1 and not stream_k, transpose_b) if fp32_regime else None
    if b_stream_depth:
        # K-streamed panels: the plan's balanced windows.
        k_chunk_tiles = kstream_k_chunk_tiles
        num_k_chunks, last_k_chunk_tiles = k_windows(k_slice_tiles, k_chunk_tiles)
    elif mcast_2d is not None:
        k_chunk_tiles, num_k_chunks, last_k_chunk_tiles = k_slice_tiles, 1, k_slice_tiles
    else:
        k_chunk_tiles, num_k_chunks, last_k_chunk_tiles = choose_k_chunking(
            k_slice_tiles, bm, bn, tile_a, tile_b, k_chunk_max
        )

    # ---- Work split: contiguous runs of units over the full grid, or the 2D map's one block per core ----
    # The 2D map's core columns: block-columns, or groups of n_subblocks consecutive ones (K-streamed, wide N).
    core_cols = num_blocks_n // n_subblocks
    if mcast_2d is not None:
        sub_w, sub_h = (core_cols, num_blocks_m) if mcast_2d == "nm" else (num_blocks_m, core_cols)
        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(sub_w - 1, sub_h - 1))])
        assignment = []
        for block in range(0, num_blocks, n_subblocks):
            m_block, n_block = divmod(block, num_blocks_n)
            x, y = (n_block // n_subblocks, m_block) if mcast_2d == "nm" else (m_block, n_block // n_subblocks)
            assignment.append((ttnn.CoreCoord(x, y), block, n_subblocks))
    else:
        all_cores, assignment = _block_assignment(grid_size, num_units)
    # ---- A delivery: multicast along block-rows (per K slice) in S panel slices, or every core reads its own A ----
    a_panel = a_panel_bytes(bm, k_slice_tiles, bn, tile_a, tile_b, k_chunk_max)
    num_a_slices = a_mcast_slices(num_k_chunks, a_panel)
    # bf16 matmul subblock (host-derived from the block + DEST budget, mechanism cap C1).
    out_subblock_h, out_subblock_w = choose_subblock(bm, bn, dest_tiles)
    a_slice_unit_rows = 0
    if mcast_2d is not None and not b_stream_depth:
        # Row-sliced A panel: units of one subblock row (whole K), at most A_MCAST_2D_SLICES_MAX slices.
        a_panel = bm * k_chunk_tiles * tile_a
        a_slice_unit_rows = out_subblock_h
        num_a_slices = a_mcast_slices(bm // out_subblock_h, a_panel, A_MCAST_2D_SLICES_MAX)
    # Stream-K: a core's run can span two block-rows; row slabs: the multicast groups are block-rows of one-block cores,
    # and a block's slabs read their own A tiles. Both read their own A.
    # One injector per slice: never with the injector-side transpose (bf16 transpose_a: every slice on one core).
    a_multi_injector = not transpose_a_in_l1 and (
        A_MCAST_2D_MULTI_INJECTOR if mcast_2d is not None else A_MCAST_MULTI_INJECTOR
    )
    b_mcast = None
    a_stream_mcast = None
    num_b_slices = 0
    if mcast_2d is not None:
        # B along block-columns next to A along block-rows: each operand crosses DRAM once.
        num_b_slices = a_mcast_slices(num_k_chunks, k_chunk_tiles * bn * tile_b, B_MCAST_SLICES_MAX)
        a_mcast, b_mcast = plan_mcast_2d(
            device,
            all_cores,
            mcast_2d,
            num_blocks_m,
            core_cols,
            a_stream_depth if a_stream_depth else num_a_slices,
            b_stream_depth if b_stream_depth else num_b_slices,
            a_multi_injector,
            a_stream=a_stream_depth > 0,
            b_stream=b_stream_depth > 0,
        )
        if a_stream_depth:
            # Streamed rows / K-streamed panels: the A channels are the reader's ring slots (stream_a_rows /
            # stream_k_windows), not the writer's panel slices.
            a_stream_mcast, a_mcast = a_mcast, None
        if b_stream_depth:
            num_b_slices = 0  # the B channels are the reader's B ring (stream_k_windows), not a resident panel's slices
    elif stream_k or num_row_slabs > 1:
        a_mcast = None
    else:
        a_mcast = plan_a_mcast(
            device,
            all_cores,
            assignment,
            num_units,
            num_grid_cores,
            num_blocks_n,
            a_panel,
            num_a_slices,
            a_multi_injector,
        )
    if a_mcast is None:
        num_a_slices = 0
    # read_a_panel (2D map): the A injector's reader reads the panel on NoC0 (not with one injector per slice).
    num_a_read_slices = num_a_slices if (mcast_2d is not None and A_READ_ON_READER and not a_multi_injector) else 0
    # Which slices the reader reads (aten_mm::a_reader_reads_slice): 0 none, 1 all, 2 the even ones.
    a_read_split = 0 if num_a_read_slices == 0 else (2 if A_READ_SPLIT_NOCS else 1)
    a_read_after_b = (
        (num_a_read_slices > 0 or a_stream_slice_rows > 0)
        and A_READ_AFTER_B
        and block_compute_ns(bm * bn, geometry.tensor_k_tiles, compute_config.math_fidelity)
        > bm * k_chunk_tiles * tile_a / A_INJECTOR_BYTES_PER_NS
    )
    # bf16 transpose_a: with the multicast the injector transposes each slice once before its send (transpose_a_slice)
    # and every core receives logical tiles; without it every core transposes its own windows (transpose_a_window).
    # a_in_cb: the CB A lands in for compute — the reader's own A windows land STORED in the alias cb_a_stored.
    transpose_a_slice = transpose_a_in_l1 and a_mcast is not None
    transpose_a_window = transpose_a_in_l1 and a_mcast is None
    a_in_cb = CB_A_STORED if transpose_a_window else CB_A_CHUNK

    # ---- Circular buffers (capacities derive from the knobs above, never from a tensor dimension) ----
    a_window_tiles = bm * k_chunk_tiles
    b_window_tiles = k_chunk_tiles * bn
    # Splat words (float32 tile quad / pair blocks, FP32_SPLAT_WORDS_BN), except tile quads on split-K combine-tree
    # plans (measured slower: see FP32_SPLAT_WORDS_BN).
    split_tree_quad = num_k_slices > 1 and not stream_k and bn == 4
    splat_words = fp32_regime and bn in FP32_SPLAT_WORDS_BN and not split_tree_quad
    # With the A multicast, cb_a_chunk is the whole A K-panel (every window's slot written once).
    a_chunk_depth = (
        num_k_chunks if a_mcast is not None else FP32_SPLAT_WORDS_A_CHUNK_DEPTH if splat_words else A_CHUNK_DEPTH
    )
    a_chunk_tiles = a_chunk_depth * a_window_tiles
    if b_stream_depth:
        # K-streamed panels: rings of a_stream_depth A windows and b_stream_depth B windows.
        a_chunk_tiles = a_stream_depth * a_window_tiles
    elif a_stream_depth:
        # Streamed rows: a ring of a_stream_depth row slices of whole K (slot i % depth holds slice i); the output a ring
        # of OUT_STREAM_DEPTH_SLICES slices' rows.
        a_chunk_tiles = a_stream_depth * a_stream_slice_rows * k_chunk_tiles
        out_block_tiles = OUT_STREAM_DEPTH_SLICES * a_stream_slice_rows * bn
    cbs = [
        # transpose_a (bf16): cb_a_stored aliases cb_a_chunk — same bytes, page size and capacity (0 extra L1).
        _cb(
            CB_A_CHUNK,
            a.dtype,
            tile_a,
            a_chunk_tiles,
            all_cores,
            alias_indices=(CB_A_STORED,) if transpose_a_in_l1 else (),
        ),
        # With the B channel, cb_b_chunk is the whole B K-panel (every window's slot written once).
        _cb(
            CB_B_CHUNK,
            b.dtype,
            tile_b,
            (b_stream_depth if b_stream_depth else num_k_chunks if b_mcast else B_CHUNK_DEPTH) * b_window_tiles,
            all_cores,
        ),
        _cb(CB_OUT_BLOCK, out.dtype, tile_out, OUT_BLOCK_DEPTH * out_block_tiles, all_cores),
    ]
    if not fp32_regime:
        # fp32_sfpu_rank1 keeps its accumulators in DEST for the whole K range: no partial CB.
        # 2D map: one row chunk (panel_rows_block packs and rounds the block chunk by chunk; dest_resident_block none).
        # Streamed rows: one slice's fp32 chunk, with a bias only (one page otherwise: the format declaration).
        if a_stream_slice_rows:
            partial_tiles = a_stream_slice_rows * bn if has_bias else 1
        elif a_slice_unit_rows != 0:
            partial_tiles = mcast_2d_chunk_rows(bm, out_subblock_h, num_a_slices) * bn
        else:
            partial_tiles = block_tiles
        cbs.append(_cb(CB_PARTIAL_ACC, ttnn.float32, tile_fp32, partial_tiles, all_cores))
    if num_k_slices > 1:
        # A node's gather slots for its children (bf16 root: Gk - 1 peers). Allocated on every core so the address is
        # the same everywhere: a child writes into its parent's slot at its own writer's (never advanced) CB base.
        cbs.append(_cb(CB_PARTIAL_GATHER, ttnn.float32, tile_fp32, max_children * block_tiles, all_cores))
    if transpose_a_slice:
        cbs.append(_cb(CB_A_TOKEN, a.dtype, CB_A_TOKEN_PAGE_BYTES, 1, all_cores))
    if splat_words:
        words_pages = 2 * bm * SPLAT_WORDS_TILE_BYTES // tile_fp32
        cbs.append(_cb(CB_SPLAT_WORDS, ttnn.float32, tile_fp32, words_pages, all_cores))
    if has_bias:
        # Streamed 2D maps: the core's one block (nothing to prefetch), unless it runs several (K-streamed, wide N).
        bias_depth = BIAS_DEPTH_BLOCKS if (not a_stream_depth or n_subblocks > 1) else 1
        cbs.append(_cb(CB_BIAS, bias.dtype, bias.buffer_page_size(), bias_depth * bn, all_cores))
    if num_a_read_slices:
        cbs.append(_cb(CB_A_LANDED, a.dtype, CB_A_TOKEN_PAGE_BYTES, num_a_read_slices, all_cores))

    # ---- Shared block-grid CT args (reader and writer decode block ids identically) ----
    block_grid_ct_args = [
        bm,
        bn,
        num_blocks_m,
        num_blocks_n,
        geometry.group_m_tiles,
        geometry.tensor_n_tiles,
    ]

    # ---- Split-K combine (CT, shared): Gk, the gather CB and its semaphore; a core's role is a runtime arg ----
    split_k_ct_args = [num_k_slices, CB_PARTIAL_GATHER, SEM_PARTIAL_GATHER]

    # ---- Reader ----
    reader_ct_args = (
        block_grid_ct_args
        + [
            geometry.tensor_k_tiles,
            k_chunk_tiles,
            geometry.a_batch_stride_tiles,
            geometry.b_batch_stride_tiles,
            int(transpose_b),
            a_in_cb,
            CB_B_CHUNK,
            geometry.k_pad_valid,
            int(a_mcast is not None),  # a_from_writer: the writer delivers the A K-panel, the reader streams B only
            int(transpose_a),
            geometry.m_tiles_per_image,
        ]
        + split_k_ct_args
        + [int(B_STORED_PAGE_ORDER and bool(transpose_b))]  # B issue order: column by column (stored pages)
        + [B_NOC1_PERIOD]  # B NoC balance: tile (k, c) on NoC1 iff (k + c + phase) % period == 0
    )
    reader_ct_args.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(b).get_compile_time_args())
    # Row bias: flag, CB, accessor (B's accessor args stand in when there is no bias: the CT layout stays fixed).
    reader_ct_args.extend([int(has_bias), CB_BIAS])
    reader_ct_args.extend(ttnn.TensorAccessorArgs(bias if has_bias else b).get_compile_time_args())
    reader_ct_args.append(num_b_slices)  # B panel slices (one channel each; 0: no B multicast)
    reader_ct_args.extend([num_a_read_slices, CB_A_LANDED, a_slice_unit_rows])  # read_a_panel (2D map)
    reader_ct_args.extend([A_READ_AHEAD_SLICES_2D, a_read_split])  # read_a_panel read-ahead, its slices
    reader_ct_args.append(int(a_read_after_b))  # read_a_panel: the A reads leave after the core's B panel
    # stream_a_rows (Refinement 7c): ring slots (0: no streamed rows), rows per slice, injector read-ahead in slices.
    stream_ahead = (
        min(K_STREAM_READ_AHEAD, a_stream_depth - 1, b_stream_depth - 1)
        if b_stream_depth
        else min(A_STREAM_READ_AHEAD, max(0, a_stream_depth - 1))
    )
    reader_ct_args.extend([a_stream_depth, a_stream_slice_rows, stream_ahead])
    # stream_k_windows (Refinement 7c): B ring slots (0: no K-streamed panels; the A ring is a_stream_depth's).
    reader_ct_args.append(b_stream_depth)

    # ---- Writer ----
    writer_ct_args = (
        block_grid_ct_args
        + [
            geometry.c_batch_stride_tiles,
            CB_OUT_BLOCK,
            # A K-panel delivery (A multicast channels only): the reader's K streaming and A layout.
            geometry.tensor_k_tiles,
            k_chunk_tiles,
            geometry.a_batch_stride_tiles,
            CB_A_CHUNK,
            geometry.k_pad_valid,
            int(transpose_a),
            geometry.m_tiles_per_image,
            # split-K peer: its fp32 partial, handed to its parent (the float32 engine packs it into cb_out_block)
            CB_OUT_BLOCK if fp32_regime else CB_PARTIAL_ACC,
        ]
        + split_k_ct_args
        # Panel slices (one channel each; 0: no multicast) and the injector's per-slice transpose hand-off.
        + [num_a_slices, int(transpose_a_slice), CB_A_STORED, CB_A_TOKEN]
    )
    writer_ct_args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer_ct_args.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    writer_ct_args.append(int(a_multi_injector and a_mcast is not None))  # one injector per panel slice
    writer_ct_args.append(int(A_ISSUE_STAGGER and mcast_2d is not None))  # A bank stagger (2D map's injectors)
    writer_ct_args.extend([a_read_split, CB_A_LANDED])  # read_a_panel: the slices the reader reads
    writer_ct_args.append(a_slice_unit_rows)  # the A panel's slice unit: K windows (0) or rows (2D map)
    a_read_ahead = A_READ_AHEAD_SLICES_2D if mcast_2d is not None else 0
    writer_ct_args.append(a_read_ahead)  # injector read-ahead in slices (0: all up front)
    writer_ct_args.append(int(EARLY_STORE_DRAIN))  # 2D map: receivers store ready output rows between A slices

    # ---- Compute ----
    if fp32_regime:
        # Whole-K window counts as CT args (a split core's own are runtime args).
        compute_kernel_source = KERNEL_DIR / "aten_mm_compute_fp32.cpp"
        compute_ct_args = [
            bm,
            bn,
            k_chunk_tiles,
            num_k_chunks,
            last_k_chunk_tiles,
            int(transpose_b),
            CB_A_CHUNK,
            CB_B_CHUNK,
            CB_OUT_BLOCK,
            tile_a,  # cb_a_chunk page size: the math RISC addresses A tiles in L1 itself
            int(transpose_a),  # A elements read from the stored (k, m) tile: swapped address arithmetic
            # Valid rows per A tile, derived per block on the core (block ids decoded as the reader does).
            geometry.m_tiles_per_image,
            geometry.m_rows_last,
            geometry.group_m_tiles,
            num_blocks_m,
            num_blocks_n,
            num_k_slices,
            CB_PARTIAL_GATHER,
            # K rotation: the A K-panel is resident in cb_a_chunk (A multicast), so compute addresses windows by index.
            int(a_mcast is not None),
            geometry.tensor_k_tiles,  # per-segment K ranges (split / stream-K)
            int(splat_words),
            CB_SPLAT_WORDS,
            # Row slabs (fp32_row_split): the core's rows of the block fold into one 1 x bn accumulator set.
            int(num_row_slabs > 1),
            # Row bias: added to the fp32 accumulators in DEST (SFPU row-broadcast add) before the block's pack.
            int(has_bias),
            CB_BIAS,
        ]
    else:
        compute_kernel_source = KERNEL_DIR / "aten_mm_compute.cpp"
        compute_ct_args = [
            bm // out_subblock_h,  # in0_num_subblocks
            bn // out_subblock_w,  # in1_num_subblocks
            out_subblock_h,
            out_subblock_w,
            k_chunk_tiles,
            int(transpose_b),
            CB_A_CHUNK,
            CB_B_CHUNK,
            CB_PARTIAL_ACC,
            CB_OUT_BLOCK,
            int(transpose_a_window),
            CB_A_STORED,
            num_k_slices,
            CB_PARTIAL_GATHER,
            int(transpose_a_slice),  # the multicast's injector transposes each panel slice once, before its send
            num_a_slices,
            CB_A_TOKEN,
            # Row bias: preloaded into DEST (dest_resident_block) or added in the downcast (bias_downcast_block).
            int(has_bias),
            CB_BIAS,
            int(BIAS_DOWNCAST_EXACT),
            # 2D map: the A panel's row slices (panel_rows_block); 0: K-window slices / no multicast.
            a_slice_unit_rows,
            # Streamed rows (Refinement 7c): rows per A slice of the ring (0: the resident panel's slices).
            a_stream_slice_rows,
        ]

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    a_addr, b_addr, out_addr = a.buffer_address(), b.buffer_address(), out.buffer_address()
    bias_addr = bias.buffer_address() if has_bias else 0
    unit_cores = {unit_start: core for core, unit_start, _ in assignment}
    dram_grid = device.dram_grid_size()
    num_dram_banks = dram_grid.x * dram_grid.y
    if stream_k:
        rank_cores = [core for core, _, _ in assignment]
        assert [(u, n) for _, u, n in assignment] == stream_k_runs(num_units, num_grid_cores), "stream-K runs"
        # (block, k_begin) -> (parent core, slot) for every non-root piece; root rank -> its child count
        sk_parent, sk_children = {}, {}
        for b, ps in sk_pieces.items():
            if len(ps) < 2:
                continue
            root_rank = ps[0][2]
            assert ps[0][0] == 0
            sk_children[root_rank] = len(ps) - 1
            for slot, (k0, _, _, _) in enumerate(ps[1:]):
                sk_parent[(b, k0)] = (rank_cores[root_rank], slot)
    for rank, (core, unit_start, num_units_this_core) in enumerate(assignment):
        # Per core: its blocks, its K range [k_tile_begin, k_tile_end) and its window count, and its split-K role.
        root_x = root_y = gather_slot = num_children = 0
        # This core's padded rows [row_begin, row_end) of its block(s): the whole block unless row slabs.
        row_begin, row_end = 0, bm * TILE
        if num_row_slabs > 1:
            assert num_units_this_core == 1, "aten_mm: row slabs run one (block, slab) unit per core"
            block_start, slab = divmod(unit_start, num_row_slabs)
            num_blocks_this_core = 1
            k_tile_begin, k_tile_end = 0, geometry.tensor_k_tiles
            role = K_SLICE_WHOLE
            m_block = (block_start // num_blocks_n) % num_blocks_m
            row_begin, row_end = slab_bounds_by_m_block[m_block][slab : slab + 2]
        elif stream_k:
            # Segments: the first may start past k = 0 (sent to its block's root), the last may end before Kt (the
            # block's root: gathers); the first segment's windows are the RT window count (kernels derive the rest).
            segs = stream_k_segments(unit_start, num_units_this_core, geometry.tensor_k_tiles)
            block_start, num_blocks_this_core = segs[0][0], len(segs)
            k_tile_begin, k_tile_end = segs[0][1], segs[-1][2]
            role = K_SLICE_PEER if k_tile_begin > 0 else K_SLICE_WHOLE
            if role == K_SLICE_PEER:
                parent_core, gather_slot = sk_parent[(block_start, k_tile_begin)]
                parent = device.worker_core_from_logical_core(parent_core)
                root_x, root_y = parent.x, parent.y
            num_children = sk_children.get(rank, 0)
            if num_children:
                assert segs[-1][1] == 0 and segs[-1][2] < geometry.tensor_k_tiles
                role = K_SLICE_ROOT if role == K_SLICE_WHOLE else role
            first_seg_k_end = segs[0][2]
            rotation_k_tiles = max(k1 - k0 for _, k0, k1 in segs)
        elif num_k_slices == 1:
            block_start, num_blocks_this_core = unit_start, num_units_this_core
            k_tile_begin, k_tile_end = 0, geometry.tensor_k_tiles
            role = K_SLICE_WHOLE
        else:
            assert num_units_this_core == 1, "aten_mm: split-K runs one (block, K slice) unit per core"
            block_start, k_slice = split_k_unit(unit_start, num_blocks_n, num_k_slices)
            num_blocks_this_core = 1
            k_tile_begin = k_slice * k_slice_tiles
            k_tile_end = min(k_tile_begin + k_slice_tiles, geometry.tensor_k_tiles)
            # Combine tree: a slice with a parent sends (PEER), the tree's root stores (ROOT); any node may gather.
            role = K_SLICE_ROOT if tree_parent[k_slice] is None else K_SLICE_PEER
            num_children = len(tree_children[k_slice])
            if role == K_SLICE_PEER:
                parent = device.worker_core_from_logical_core(
                    unit_cores[split_k_unit_id(block_start, tree_parent[k_slice], num_blocks_n, num_k_slices)]
                )
                root_x, root_y, gather_slot = parent.x, parent.y, tree_slot[k_slice]
        if not stream_k:
            first_seg_k_end = k_tile_end
            rotation_k_tiles = k_tile_end - k_tile_begin
        core_k_chunks, core_last_k_chunk_tiles = k_windows(first_seg_k_end - k_tile_begin, k_chunk_tiles)
        k_range_rt = [k_tile_begin, k_tile_end, core_k_chunks, core_last_k_chunk_tiles, role]
        # K rotation (float32 engine only: the bf16 matmul_block consumes the multicast panel in K order). With the A
        # multicast the period stays inside the core's first panel slice. Stream-K: one rotation per core, sized on its
        # longest segment; each segment starts at window k_rotation % (its own windows) (kernels).
        first_slice_windows = max(1, core_k_chunks // num_a_slices) if a_mcast is not None else None
        k_rotation = (
            rank
            % k_rotation_period(
                div_up(rotation_k_tiles, k_chunk_tiles), k_chunk_tiles, first_slice_windows, num_dram_banks
            )
            if fp32_regime
            else 0
        )
        b_issue_rotation = rank % k_chunk_tiles if B_BANK_STAGGER else 0
        # The group's first unit (core) is its A injector (fixed sender 0 of every slice channel).
        if mcast_2d is not None:
            a_injector = (unit_start % num_blocks_n) // n_subblocks == mcast_2d_a_sender(
                0, unit_start // num_blocks_n, core_cols, False
            )
        else:
            a_injector = a_mcast is not None and unit_start % num_blocks_n == 0
        # B NoC balance: this core's NoC1 share (carve-out: B streams under B_NOC1_MIN_TILES stay on NoC0). Row slabs:
        # on (a block's slabs re-read its B panel; measured attention 20.4 -> 19.4 us).
        # B channel: the injector reads one B panel on NoC0, the others none.
        b_noc1_share = b_mcast is None and (
            (num_units_this_core if stream_k else (k_tile_end - k_tile_begin) * num_blocks_this_core) * bn
            >= B_NOC1_MIN_TILES
            or num_row_slabs > 1
        )
        reader_rt[core.x][core.y] = (
            [a_addr, b_addr, block_start, num_blocks_this_core]
            + k_range_rt
            + [b_issue_rotation, num_children, int(b_noc1_share), rank % B_NOC1_PERIOD]
            + [k_rotation]  # first K window streamed (windows wrap)
            + [row_begin, row_end]  # row slab: the A tiles it touches
            + [bias_addr]
            + [int(a_injector)]  # read_a_panel: this core reads its block-row's A panel
        )
        writer_rt[core.x][core.y] = (
            [out_addr, block_start, num_blocks_this_core, a_addr]
            + k_range_rt
            + [root_x, root_y, gather_slot]
            + [row_begin, row_end, int(num_row_slabs > 1)]  # row slab: its rows of each output tile
        )
        compute_rt[core.x][core.y] = [
            num_blocks_this_core,
            core_k_chunks,
            core_last_k_chunk_tiles,
            role,
            block_start,
            num_children,
            int(a_injector),
            k_rotation,  # first K window consumed (windows wrap)
            k_tile_end,  # the last segment's K end (stream-K: earlier segments end at Kt)
            row_begin,  # row slab: padded block rows swept
            row_end,
        ]

    ablation_defines = [(name, "1") for name in PERF_ABLATION_DEFINES]
    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_mm_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        defines=ablation_defines,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_mm_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        defines=ablation_defines,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )

    # The op's own ComputeConfigDescriptor (never the caller's object): the resolved fidelity / sync mode,
    # fp32 DEST (required by validate), plus the per-CB unpack-to-dest table this op owns. bf16: the fp32
    # partial is reloaded losslessly by the downcast copy (never through the 19-bit SrcA). fp32: the B tiles
    # are staged into DEST at full precision for the SFPU (math_fidelity has no effect on that path).
    kernel_compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=compute_config.math_fidelity,
        math_approx_mode=compute_config.math_approx_mode,
        fp32_dest_acc_en=True,
        dst_full_sync_en=full_sync,
    )
    unpack_modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
    unpack_modes[CB_B_CHUNK if fp32_regime else CB_PARTIAL_ACC] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if has_bias and not fp32_regime and not BIAS_DOWNCAST_EXACT:
        # The FPU bias add (add_bias_bcast_rows) reads the partial through SrcA: no unpack-to-dest on it.
        unpack_modes[CB_PARTIAL_ACC] = ttnn.UnpackToDestMode.Default
    if has_bias and fp32_regime:
        # The float32 bias tiles are staged into DEST at full precision like B (the SFPU adds them there).
        unpack_modes[CB_BIAS] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if num_k_slices > 1:
        # A node reloads its children's fp32 partials losslessly too (packer-L1-accumulated onto its own partial).
        unpack_modes[CB_PARTIAL_GATHER] = ttnn.UnpackToDestMode.UnpackToDestFp32
    kernel_compute_config.unpack_to_dest_mode = unpack_modes

    compute_kernel = ttnn.KernelDescriptor(
        kernel_source=str(compute_kernel_source),
        core_ranges=all_cores,
        compile_time_args=compute_ct_args,
        defines=ablation_defines,
        runtime_args=compute_rt,
        config=kernel_compute_config,
    )

    # Split-K: the roots' gather semaphore (a peer increments its root's after its partial landed).
    semaphores = []
    if num_k_slices > 1:
        semaphores.append(ttnn.SemaphoreDescriptor(id=SEM_PARTIAL_GATHER, core_ranges=all_cores, initial_value=0))
    program = ttnn.ProgramDescriptor(kernels=[], semaphores=semaphores, cbs=cbs)
    if a_mcast is not None:
        # Slice s on channel s (semaphore s): attached back to back, so the writer chains their CT / RT offsets from
        # the first channel's named offsets.
        # The 2D map has no split-K gather: its A channels may use ids up to the B channels' first.
        a_sem_limit = num_a_slices if mcast_2d is not None else SEM_PARTIAL_GATHER
        for s, channel in enumerate(a_mcast):
            prefix = A_MCAST_PREFIX if s == 0 else f"{A_MCAST_PREFIX}_s{s}"
            channel.attach(program, prefix, [writer_kernel], s)  # semaphores + channel args, in place
            assert channel.next_semaphore_id() <= a_sem_limit, "aten_mm: A channel semaphores overlap the gather"
    else:
        ttnn.attach_absent_mcast(writer_kernel, A_MCAST_PREFIX)
    # Streamed rows: ring slot s on channel s (a data-ready and a consumer-ready semaphore each), reader.
    next_sem = num_a_slices
    if a_stream_mcast is not None:
        for s, channel in enumerate(a_stream_mcast):
            prefix = A_STREAM_PREFIX if s == 0 else f"{A_STREAM_PREFIX}_s{s}"
            channel.attach(program, prefix, [reader_kernel], next_sem)
            next_sem = channel.next_semaphore_id()
    else:
        ttnn.attach_absent_mcast(reader_kernel, A_STREAM_PREFIX)
    if b_mcast is not None:
        # B slice s on channel s (semaphore S_a + s), chained from the first channel's offsets in the reader.
        for s, channel in enumerate(b_mcast):
            prefix = B_MCAST_PREFIX if s == 0 else f"{B_MCAST_PREFIX}_s{s}"
            channel.attach(program, prefix, [reader_kernel], next_sem)
            next_sem = channel.next_semaphore_id()
            assert next_sem <= NUM_PROGRAM_SEMAPHORES, "aten_mm: B channel semaphores"
    else:
        ttnn.attach_absent_mcast(reader_kernel, B_MCAST_PREFIX)
    program.kernels = [reader_kernel, writer_kernel, compute_kernel]
    return program
