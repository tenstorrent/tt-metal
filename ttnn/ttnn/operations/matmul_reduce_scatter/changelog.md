# matmul_reduce_scatter — changelog

## Phase 0 — core implementation

- **SUPPORTED**: dtype {bfloat16}; weight_dtype {bfloat16, bfloat8_b}; layout {TILE}; alignment {tile_aligned};
  cluster_axis {0, 1}; scatter_dim {-1, -2}; topology {Linear, Ring}; num_links {1, 2}. Keyword `output_dtype`
  {bfloat16, float32}.
- **Design**: one generic_op (MeshProgramDescriptor, one program per chip). 2D-multicast matmul on up to 11×10 cores
  (A resident per round for column stripes / W for row bands), partials packed fp32 in L1; the stock line chain run
  as an L1-landing relay: each matmul core adds its own partial to the arrival (`add_tiles(cb_partial, cb_land)`, two
  fp32 CB operands) and hands the sum to a port core (one per link and direction) that pulls it and writes it over the
  fabric into the same core's landing slot on the neighbour. Ready fence + per-round credits on persistent global
  semaphores; one flushed arrival increment per 8 cores.
- **Accuracy**: bit-exact with stock `ttnn.linear(fp32, HiFi4, fp32 DEST)` + `ttnn.reduce_scatter(Linear)` on the two
  Mistral-5-Flash cases and two more seeds (0 / 901,120 elements differ on every chip, fp32 output); the bf16 output
  equals `ttnn.typecast(stock)` (final sum rounded to nearest-even by an SFPU typecast in DEST; the packer's own
  fp32→bf16 conversion differed in ~7.6% of elements). Precision vs fp32 torch (bf8b W): PCC 0.9999999, rel-RMS 6.2e-4
  (fp32 out).
- **Golden** (box: 4 Galaxy chips, system mesh 4x1; `test_op` + `test_regression` + `test_fabric_configs`):
  166 supported_pass, 312 xfail_expected, 0 xpass_drift, 0 xfail_wrong_mode; 2 FABRIC_1D_RING cells error at mesh
  open (the box offers only a 2x1 mesh under 1D ring — not the op). Ring cells are pruned on this box (no wrap link)
  and `test_ring_mock.py` / LOOSE_CASES collect nothing on the 4x1 system mesh.
- **Perf** (perf_focus_measure.py, eval/ccl_perf protocol, 1×4 FABRIC_2D, fp32 out): K=1792 320.2 µs fastest /
  333.3 µs slowest; K=640 256.2 / 262.9 µs (stock in the model: 493 / 441 µs). Not dispatch-bound (gap 0.42 µs).
  Host: 0.43 ms per call with changing tensor addresses (per-chip programs cached per signature, addresses patched).
- **Issues fixed during build/verify**: port sender held staged pages while waiting (deadlock on 1-tile pieces);
  multi-page `cb_pop_front` straddled the CB end (watcher assert); per-size scratch tensors leaked L1 across call
  signatures → identical CB lists on every chip (same addresses) instead; packer fp32→bf16 not RNE → SFPU typecast.
- **Tests added**: `test_matmul_reduce_scatter.py` (accuracy 6 shapes, bit-exact 4 cases × 2 output dtypes, each
  partial once), `test_matmul_reduce_scatter_precision_baseline.py`, `perf_focus_measure.py`, `run_golden.sh`,
  `debug_util.py`, `tools/zones.py`.

## Refinement 1 — Narrow operand formats: bfloat8_b activations and bfloat4_b weights

- **SUPPORTED**: dtype += bfloat8_b; weight_dtype += bfloat4_b (TARGET reached on every axis).
- Reused: the whole path (operand CB pages and the multicast sizes already follow the tensor's tile bytes; the matmul
  helper unpacks block floats). Added: nothing but the two SUPPORTED values.
- **Golden slice** (`test_op` -k bf8b-activation / bf4b-weight cells + the 640×1536×2048 shape): 320 passed, 0 failed.
  Precision probe (4x1, cluster_axis 0): bf8b×bf4b PCC 0.999999, rel-RMS 1.6e-3; bf16×bf4b 0.999993 / 5.0e-3.
- Acceptance test 12/12 (bit-exact cases untouched).

## Perf 1

**Reference** (measured before any experiment, the instrumented op at e02ac11c53a, `perf_focus_measure.py` =
eval/ccl_perf protocol on a (1,4) FABRIC_2D mesh, 5 experiments × 100 patterns × 5 calls, fp32 output; JSON in
`generated/solo_perf/r1_ref/`):

| Case | fastest | slowest | per chip (dev0..3) |
|---|---|---|---|
| K=1792 (perf focus) | 318.5 µs | 334.4 µs | 327.6 / 332.1 / 324.8 / 326.2 |
| K=640 | 256.2 µs | 263.0 µs | 259.6 / 259.3 / 259.3 / 259.3 |

**Breakdown** (stage zones, MRS_ZONES=1, one call; `generated/solo_perf/r1_ref/zones_K*.txt`):

| Stage | K=1792 | K=640 | Part SOL / note |
|---|---|---|---|
| matmul (c_mm, 4 slices) | 117 µs | 45 µs | 85 / 30 µs (HiFi4, 110 cores) |
| end-chip link active (ps_unit − ps_stage_wait) | ~222 µs | ~223 µs | 10.81 MB / 2 links → ~24.3 GB/s per link (prompt: 22.5–24 measured on this Galaxy; rated 50) |
| end-chip sender idle on staged data | 52 µs (29 first slice + 23 mid-run) | 27–31 µs (11 + ~18) | pull of one 32 KB piece per barrier |
| middle chips: relay adds start | after all 4 MMs (117 µs) | after 45 µs | MM_LEAD = G |
| middle chips: kernel span vs end chips | 331 vs 281 µs | 261 vs 257 µs | the tail |

Back to back (the harness) the ready fence couples consecutive calls, so every chip runs at the pace of the slowest:
on K=1792 the middle chips' ~50 µs tail is the fastest chip's loss too (318 µs vs 281 µs single-call end chip).
Ranked headroom: (1) K=1792 middle-chip tail ~50 µs (OVERLAP); (2) end-chip sender starvation 20–23 µs mid-run on both
cases (TRANSPORT); (3) matmul 32 µs over SOL at K=1792 / 15 µs at K=640 (compute; feeds the tail and the first send).

**Portfolio** (3 ideas, one perf-part-optimizer each; the data-movement calculator refuses L1-to-L1 pulls and fabric
schedules, so the transport idea went out unranked):

| Idea | Kind | Verdict | Measured (fastest / slowest, vs reference) | Domain |
|---|---|---|---|---|
| relay_cut_through: line steps ordered by expected input arrival + MM_LEAD = 2 | OVERLAP | **WIN** | K=1792 282.1 / 297.2 (−37.9 / −37.2); K=640 null | line, any G; stock interleaved order with lead < G measured +26..28 µs (so both ship together; ring keeps lead = G) |
| port_pull_pipeline: two pieces' reads in flight (trids), D_STAGE 4, FLUSH_GROUP 4 | TRANSPORT | **WIN** (small) | K=640 254.8 / 260.7 (−1.4 / −2.3); K=1792 313.1 / 328.0 (−5.4 / −6.4). Pipelined pull alone null (the end links are fabric-rate bound: ~23 GB/s continuous); FLUSH_GROUP 16 +8 / +15 µs | everywhere |
| matmul_floor: kb / subblock / W-window depth / W prefetch | compute | NULL | best (kb ≤ min(28, Kt/2)) K=1792 316.6 (−1.8, noise 5.6), K=640 flat. Compute alone reaches 87.9 µs (SOL 85) with one K-block; the 11 W-sender cores' DRAM reads (~9 GB/s each) bind at ~113 µs | — |

**Graduated** (one path everywhere, the replaced code deleted): arrival-ordered line steps + MM_LEAD 2 (carve-out: ring
keeps lead = G — a low lead with the interleaved order is a measured regression and no ring arrival rule was measured);
pipelined port reader, D_STAGE 4, FLUSH_GROUP 4. Integration fix: the CBs spanning rect + ports are now declared first
(the port-only stage and the rect-only CBs then share addresses on disjoint cores) — before that the deeper stage
overflowed the port cores' L1 on 22 golden cells (a dead gap under the shared CBs); the plan's L1 check now covers the
port cores (`_port_footprint`).

**Whole op after Perf 1** (same protocol): K=1792 **279.2 µs fastest / 293.3 µs slowest** (−39.3 / −41.0,
`ccl_perf compare`: win); K=640 **255.2 / 262.3** (−1.0 / −0.7: win). vs SOL (fp32 wire terms): K=1792 279.2 / 85.0
(matmul-bound SOL) = 3.3×, measured − SOL = 194 µs, of which ~150 µs is the link rate (rated 50 vs ~23 GB/s measured).
Golden: `test_op` + `test_regression` + `test_fabric_configs` green apart from the 2 FABRIC_1D_RING setup errors
(box limitation); acceptance 12/12 incl. bit-exact. Guard set: the two model cases (both improved); the changes are
path-agnostic (step order / lead / port pull), not separately timed on other shapes.

### Helper bypasses — none
(The pipelined pull uses the raw NoC transaction-id API — `noc_async_read_set_trid` / `noc_async_read_barrier_with_trid`,
the same calls as kernel_lib's `set_read_trid` / `async_read_barrier_with_trid`; no compute helper was bypassed.)

## Perf 2

**Reference**: the op after Perf 1 (64c75d91c7a), same protocol: K=1792 **279.2 µs fastest / 293.3 µs slowest**;
K=640 **255.2 / 262.3** (`generated/solo_perf/r2_ref/`).

**Breakdown** (zones, one call; `generated/solo_perf/r2_ref/zones2_K*.txt`):

| Stage | K=1792 | K=640 | Note |
|---|---|---|---|
| end chip: first piece staged (port idle at the start) | 41–43 µs | 19–21 µs | first matmul incl. the resident A slab load |
| end chip: link busy to the end | ~227 µs | ~231 µs | 10.81 MB / 2 links → 23.4–23.8 GB/s per link; packets 3+3+2 fp32 tiles per piece (12 / 12 / 8 KB) |
| middle chips: kernel end − end chips' link end | ~14–21 µs | ~2–9 µs | final adds after the last arrivals |
| matmul c_mm | 117 µs (middle chips stretched to 133–141 by MM_LEAD 2) | 45 µs | Perf 1 matmul_floor: compute alone 88 µs; the 11 W-sender cores' DRAM reads bind |

Ranked headroom on the fastest chip: (1) end-chip link time ~227–231 µs — per-packet efficiency (TRANSPORT);
(2) end-chip start latency 41 / 19 µs (OVERLAP); (3) W supply → matmul → start latency and middle-chip MMs.

**Portfolio** (3 ideas, one perf-part-optimizer each):

| Idea | Kind | Verdict | Measured | Domain |
|---|---|---|---|---|
| first_send_latency: staggered multicast senders (A row y → column y % gx, W column x → row (x+1) % gy), so no core reads both A and W | OVERLAP | **WIN** | K=1792 270.9 / 286.1 (−8.4 / −7.2); K=640 251.2 / 259.0 (−4.0 / −3.3); end-chip start 43 → 35–36 µs (K=1792), 21 → 17–18 µs (K=640); first matmul 40 → 32 µs. Also measured: 2 rounds (bn=2) +46 / +54 µs (small pieces cost the link more); KB_MAX 7 worse | everywhere (gx or gy = 1 degenerates to the old single sender) |
| full_packets: 14.4 KB packets scattered across core boundaries | TRANSPORT | NULL | isolated stream at the op's load, 2 links: 12/12/8 KB packets 23.84 GB/s/link, full 14.4 KB 24.02 (−0.74%, ~1.7 µs); 8 KB 23.31; 4 KB 14.31 (packet-rate bound). The link is byte-rate bound above ~8 KB packets; not built into the op | — |
| w_read_spread: W reads spread over 2–4 cores per column / one contiguous request per K row (bank remap) | compute DM | NULL | c_mm flat (113–118 µs vs 117); remap in-op K=1792 −0.4 (noise), K=640 slowest +1.1 (reject). Reads cost ~17–20 µs at kb=28 but neither more readers nor fewer requests helps: a per-K-block latency (DRAM round trip + barrier + handshake), not bandwidth | — |

**Graduated**: staggered senders as the only path (reader flags + host `McastSenderPlacement.Staggered`); the old
fixed-corner senders deleted.

**Whole op after Perf 2**: K=1792 **271.9 µs fastest / 284.9 µs slowest** (−7.3 / −8.5 vs the round's reference,
`ccl_perf compare`: win); K=640 **251.7 / 258.7** (−3.5 / −3.6: win). From Phase 0: K=1792 320.2 → 271.9 fastest
(−15%), 333.3 → 284.9 slowest; K=640 256.2 → 251.7. vs SOL (fp32 wire, sol_terms_fp32_wire): K=1792 271.9 / 85.0 =
3.2× (measured − SOL = 187 µs); the end chips are now ~35 µs of start latency + ~227 µs of link time at the measured
~23.8 GB/s per link (rated 50: the eth term at the measured rate is ~227 µs, which the isolated full_packets bench
confirms as this box's transport floor for 10.81 MB over 2 links). Stock in the model: 493 µs (K=1792) / 441 µs (K=640).

**Golden** (final, `generated/solo_golden/matmul_reduce_scatter/final`): 478 supported_pass, 0 xfail_expected,
0 xpass_drift, 0 xfail_wrong_mode, 2 supported_fail = the FABRIC_1D_RING mesh-open setup errors (box limitation);
3 regression tests pass. Acceptance 12/12 incl. bit-exact (fp32 and bf16 outputs). Guard set: both model cases
improved; the change only moves which core reads/multicasts, every path shares it.

### Helper bypasses — none
(The staggered senders use the kernel_lib Mcast helper's own `McastSenderPlacement.Staggered`.)
