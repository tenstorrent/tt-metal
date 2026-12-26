# all_gather_rms_norm — changelog

## Phase 0 — gather-first, multicast transport, stock statistics (bit-exact)

- **SUPPORTED**: dtype {float32, bfloat16}; fp32_dest_acc_en {True}; layout TILE; alignment tile_aligned; rank 2-4;
  gamma {gamma, no_gamma} × {float32, bfloat16} × {TILE, ROW_MAJOR sticks}; memory_layout INTERLEAVED;
  cluster_axis {0, 1}; topology {Linear, Ring (line schedule; Ring validated against the live cluster)}; num_links {1, 2}.
- **Design**: every chip multicasts its raw slice into every peer's output (fabric chip-level multicast, one stream per
  direction and link, fused write + increment per row to the row's stats core). One stats core per tile row runs a copy
  of ttnn.rms_norm's statistics (layernorm_large_tensor.cpp:295-382) over the full gathered row in column order as the
  slices land; its 1/RMS tile goes to the normalize workers (contiguous output-tile ranges over the whole grid), which
  normalize in place. Ready fence through a hub core (global-semaphore counters, re-armed by decrement).
- **Accuracy**: bit-identical to `ttnn.all_gather` + `ttnn.rms_norm` on the perf case (0 differing elements on every
  chip; 3 seeds in the acceptance test plus the prompt's N(0.05, 0.7) distribution in the precision test). bf16 PCC
  0.9999985, rel RMS 1.88e-3 vs fp32 torch.
- **Golden**: 520 supported_pass / 0 supported_fail / 6320 xfail_expected / 0 drift (4x1 system mesh).
- **Perf (perf case, eval/ccl_perf protocol, 5 experiments)**: fastest chip 176,985 ns, slowest 178,630 ns
  (4.91x SOL, +140.9 µs over SOL 36,045 ns; stock 222,400 ns; earlier non-exact norm-first pilot 155,184 ns).
- **Issues fixed during build**: the writer shipped the column 1/RMS tile before stock's in-place `unary_bcast`
  replaced it (output valid only in column 0) — the broadcast now goes to its own fp32 CB (same op and format).
- **Tests added**: test_all_gather_rms_norm.py (7 shapes + `test_bit_exact_vs_stock`, 3 seeds),
  test_all_gather_rms_norm_precision_baseline.py, perf_focus_measure.py (ccl_perf on an explicit 1x4 mesh),
  zone_breakdown.py.

## Perf 1 — fan-out tournament (5 ideas: 3 graduated, 1 superseded, 1 dropped)

Focus case (1,1,640,1408) bf16, 1x4 line (cluster_axis 1, Linear), 2 links, gamma TILE bf16, HiFi4 + fp32 DEST,
FABRIC_2D_TORUS_XY, 14 KiB + 64 B payload. Box: bh-glx-120-a08u02 (Blackhole Galaxy, chips 0-3). Every number is the
eval/ccl_perf protocol (5 experiments) through `tests/.../perf_focus_measure.py` (the golden `perf_measure.py` collects
nothing on this box's 4x1 system mesh: INTERNALERROR in mesh_fixtures).

**Whole op: fastest chip 176.95 -> 149.29 us (-27.7 us, -15.6 %), slowest 178.62 -> 150.93 us.** vs SOL 36,045 ns
(QB2 ring at 50 GB/s): 4.91x -> 4.14x, +113.2 us over SOL. On this box the link is ~24 GB/s per direction (Galaxy fabric
golden), so the Linear busiest cut (3 slices = 5.41 MB over 2 links) has a link floor of ~112.6 us; with packed packets
the transport alone measures 122.5 us total (incl. fence/launch).

### Measured breakdown (before)

Cumulative ablation (`AGRMS_ABLATE`, payload stubbed, sync kept), fastest chip:

| run | us | part SOL / note |
|---|---|---|
| full | 176.95 | |
| transport only (all local work stubbed) | 127.9 | link floor 112.6 (24 GB/s/link); ~107 above the floor -> near saturated |
| local work only (transport stubbed) | 102.8 | |
| stats only | 61.1 | ~40 above floor: one row's sequential chain, 0.23 us/tile |
| normalize only | 50.7 (norm compute stub: no change) | DRAM-bound: 29.3 above floor vs 28.9 estimated DRAM pass |
| everything stubbed (floor) | 21.3 | launch + fence + CB/semaphore scaffolding |

Overlap loss = full - transport alone = 49 us. Steady-state zones (traced, last of 3 calls, `zone_steady.py`):
fence wait 12.5 us on chips 0/1 (launch skew), last landing ~151 us (transport 10-20 us slower than alone: DRAM/NoC
contention), then the **tail: stats chain of the last row 14.3 us + normalize 11.4 us**. Ranked by headroom: overlap
tail (~22 us above its part SOL), stats chain rate, transport slowdown in the op (~10-20 us), transport vs link (~5-15 us).
`/perf-calculator` sweep `ca1e8c55`: stats reader batch 4 blocks (16 tiles) 17.5 us vs current 1 block 22.35 us (beats
the tie band) -> shipped inside idea 2.

### Portfolio and verdicts

| # | idea (kind) | isolated result | in combination | verdict |
|---|---|---|---|---|
| 2 | stats chain: accumulator held in DEST over 8-block groups (lossless fp32 round trip removed), FPU x*x square for bf16 x, 4-block read-ahead (local/overlap-critical) | stats-alone 61.15 -> 39.9; whole op 177.0 -> 163.7 | 176.95 -> **163.73** / 178.62 -> 165.60 | **graduated** |
| 5 | R3 resident stats rows: row stays in the stats core's cb_in, normalize reads x L1->L1, stats core moved among its row's normalize workers (overlap / DRAM contention) | 176.95 -> 166.67 (residency without the move: +16 us, NoC0 congestion) | 163.73 -> **153.25** / 165.60 -> 154.75 | **graduated** |
| 3 | packed scatter-write fabric packets: full run_pages packets from up to 4 in-bank runs, packets across row ends, one landing inc per (row, link) (transport); fewer increments (inc every 2/4 rows) measured flat / regressing (coarser landing lengthens the tail) | focus -1.8; transport alone 127.9 -> 123.0 | 153.25 -> **149.29** / 154.75 -> 150.93; transport alone 127.5 -> 122.5 | **graduated** |
| 4 | column-ordered landing: E2 paced behind E1, W3 behind W2 by 4 rows (overlap) | 176.86 -> 165.87; regressed 640x384 +4.4, 640x512 +2.9 | focus 153.25 -> 153.04 (flat, slowest +0.5); 640x384 +6.4 (+7.7 %), 640x512 +4.6 (+5 %); 640x1792 -3.2 (in band) | **not graduated: superseded** by 2+5 (the tail it ordered is gone) |
| 1 | row-striped normalize (rows to ~12-worker groups, per-row rinv unicast) (overlap) | 176.96 -> 171.73 (-3 %, edge of band); NoC multicast of rinv: write-ack stalls up to 43 us under load | conflicts with 5 (same normalize split), smaller win | **dropped** (5 supersedes) |

Precision: every graduated path is bit-identical to stock on the focus case (test_bit_exact_vs_stock, 3 seeds, 0
differing elements every chip) at the user's config; no precision option was traded. The FPU square on a fp32 x is
NOT exact (234k differing elements per chip: srcA holds tf32) -> fp32 x keeps the SFPU square (correctness carve-out).

### What graduated, and how widely

- **Stats chain (4122bcdf77c):** one path everywhere; the stock per-block accumulator loop and the one-block-per-barrier
  reader are deleted. Carve-out: FPU square only when x is bf16 (`incorrect` for fp32 x, measured). Read-ahead pushes one
  block at a time (a multi-block push across the CB end is illegal; partial batches occur at landing waits).
  cb_xmm2 grows to one group (32 fp32 tiles, +96 KB per worker). Domain (base -> candidate, isolated): 640x384 86.5 -> 83.0,
  640x1792 219.8 -> 204.4, 640x1408 fp32 319.2 -> 313.0.
- **Resident rows (6fa18e9e8ae):** resident whenever `rows_per_stats * row_pages * tile <= 1 MiB` (RESIDENT_ROWS_BYTES;
  bf16 gathered W <= 16384 at one row per stats core), else streaming cb_in (L1 cannot hold it: feasibility carve-out).
  Stats core colocated with its row's normalize workers when rows_per_stats == 1 (else the contiguous assignment).
  Isolated domain: 640x1792 -7.4 %, 2048x1408 -9.1 %, 640x384 / 4096x256 / 64x4352 (streaming) flat.
- **Packed packets (277eeeb1c1b):** one path everywhere; `for_each_own_chunk` replaced by `for_each_own_packet`
  (host count `_port_packets`). No carve-out: 128x1408 +1.2 % is inside the noise band (flat is not an exception).

### Guard set (base b11745bae25 vs HEAD, same session, fastest chip us)

| per-chip shape | base | HEAD | delta |
|---|---|---|---|
| 640x1408 (focus) | 176.95 | 149.29 | -15.6 % |
| 128x1408 | 73.95 | 54.55 | -26 % |
| 640x384 | 86.51 | 61.56 | -29 % |
| 640x512 | 95.64 | 69.32 | -28 % |
| 640x1792 | 219.82 | 186.58 | -15 % |
| 1024x256 | 121.52 | 75.29 | -38 % |
| 64x4352 (streaming, not resident) | 172.46 | 105.29 | -39 % |

No regression; slowest chip improved on every shape; no case dispatch-bound (max gap 0.50 us). Golden suite
(test_golden.py::test_op + test_regression.py, verify_supported): **520 supported_pass / 0 supported_fail / 6320
xfail_expected / 0 drift**, regression tests 9/9 — unchanged from Phase 0. Acceptance suite 10/10 (bit-exact 3 seeds).

### Data-movement estimates (`estimate.py report`)

Sweep ca1e8c55 (Perf 1, stats reader): 6 candidates evaluated, 5 shortlisted, 2 built and measured; predicted best
`stats_reader batch=16` measured best (rank 1, selection slowdown 0 %). Measured part-alone (stats reads, compute
stubbed, minus floor): current_batch4 20.6 us (est 22.35), batch=16 10.7 us (est 17.5; the built reader also reads into
the resident row, so it never waits on CB space).

### What binds now (steady zones, HEAD)

Last landing ~121-127 us, stats chain of the last row done ~140 us (13-19 us), normalize done ~149 us (~9 us); chips 0/1
still wait ~8 us at the ready fence. Next targets: the post-landing chain (compute-bound, ~98 ns/tile), the residual
normalize tail (row-striped split on top of residency), the fence skew.

### Helper bypasses

| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| ckl::eltwise_chain (CopyTile + Square) | capability | no BinaryFpu form that feeds ONE CB tile as both srcA and srcB (x*x by ELWMUL from a single cb_in tile); the chain can only square via copy-to-DEST + SFPU | 47980 (stats compute-alone, SFPU chain) | 38550 (FPU mul_tiles) | all_gather_rms_norm_compute.cpp:135 |
| ckl::reduce (reduce_helpers_compute.hpp) | capability | no form that keeps a cross-block fp32 accumulator (held in DEST over a group, round-tripped through an UnpackToDestFp32 CB between groups) and applies a final x(1/W) in DEST before the pack, in stock's exact op order; the stock raw loop (already bypassed in Phase 0) is regrouped | n/a: the helper's op order would change the fp32 rounding (bit-exactness is the requirement) | stats-alone 61150 -> 49920 with the regroup | all_gather_rms_norm_compute.cpp:156-165 |
| no helper covers this (fabric send family) | capability | no kernel_lib fabric-send helper: scatter-write packets (up to 4 pieces) and fused scatter-write + atomic-inc headers are raw fabric API | n/a | transport alone 127480 -> 122470 | all_gather_rms_norm_port_sender.cpp:159,176 |

All ideas measured: 3 graduated, 1 superseded in combination (landing order), 1 dropped (row-striped normalize, superseded
by resident rows); focus case faster by 27.7 us on the fastest chip (27.7 us on the slowest), no regression.
