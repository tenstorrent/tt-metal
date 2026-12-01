# GE.1: a device-side gather engine for packed chunks (PACKED_GATHER_ENGINE)

Owner task (2026-12-01): replace the host-planned, host-launched history / key send pieces of a packed chunk (GH.1's
plan) with a device-side "download manager", and measure its placement (column 11 vs row 0). Packed chunks only:
single requests never build a gather-hide plan (cross_branch_mismatch_8192 = 0).

## 0. Attempt 2 (the overseer's notes on attempt 1)

- **(1) Placement: column 11** (unchanged; section 4). ge_region_types_measured = 2 (attention + indexer, the
  index-key decode type).
- **(2) ge_compute_worse from the device clock stamps.** The compute spans of the gather-hide regions run from the
  region's start to the end of its own steps. A new diagnostic stamp, `end_own`, excludes the history packs a region
  carries after its steps: the two plans place the packs in different regions, and GH.1 sometimes puts them in
  unstamped ones. The spans are summed over the regions both sides stamped, worst chip per run, median and p90 over 8
  stamped runs. The rt-profiled device ms are a diagnostic only (K-83). Result: **0 cells worse**. On the engine's
  cells, on's compute is 0.56-0.88 ms *lower* than off's.
- **(3) No rung may get worse.** I added the 4x2k 262144 and 524288 cells and the metric ge_wall_worse; the result is
  0. The engine is now chosen per chunk from runtime data (GATHER_ENGINE_MIN_HIST, section 2a). The A/B's wall rounds
  are now 20, run in ABBA order. With 10 rounds in a fixed off-then-on order, a 262k cell where both sides ran the
  *same* path measured -1.44 ms (noise).
- **(4)** README `## How to call` added (ttnn/ttnn/bringup/gather_engine_ttnn/README.md).
- **Found and fixed: DS41-440.** The first attempt-2 gate lost wall at 786k / 1M (-0.43 / -1.44 ms) while exposure fell
  1.6 / 3.0 ms. In about 1/3 of the engine's runs, region attn 6 took 6.5-9.7 ms on every chip (1.5 ms usually), and
  the later drains came out empty: the compute had waited for the engine's whole walk. The cause: ENGRAM_ASYNC's
  worker thread uploads layer 14's engram rows at a random moment, and a host write by default waits for **every**
  sub-device. The fix: `mesh.set_sub_device_stall_group([SubDeviceId(0)])` after an engine region's sub-device load
  (the next load resets it). This is safe because no host write inside a region targets a buffer the engine touches.

## 1. Design as built

- **Op** `ttnn.bringup.gather_engine` (new native C++ op, `ttnn/ttnn/bringup/gather_engine_ttnn`, agent rule 21). It has two
  programs, each with a plan made once:
  - **engine**: one home core and one port core per fabric direction and link (the owned send's 9 cores of
    column 11). A launch walks a static piece table: one `[1, 1, 16, 64]` uint32 DRAM buffer per mesh, written once a
    chunk. Each core walks from its own cursor, an L1 word that survives launches and is tagged with the chunk, one
    quantum at a time.
  - **signal**: one core of the compute side writes the engine's control word (`gen << 2 | run / back-off / stop`)
    into every engine core, in queue order after the compute step before it.
- **A quantum's send** is the owned send (tt/owned_gather.py) cut to the quantum's rows. The last packet of each
  (quantum, destination, link) carries the pages it sent as a fused atomic increment of the destination's deadline-slot
  counter. Receivers therefore count pages, and a sender may stop between any two quanta. Every chip walks the same
  table in the same order. There is no consensus and no per-launch handshake: a history or key buffer's previous
  readers run before their layer's MoE all-to-all, which every chip passes before it starts the next chunk.
- **Table** (tt/gather_hide.Hide._e_init), built on the host at the chunk's start from runtime data. For each KV /
  index source s, in reader order:
  - **H(s)**: every segment's history [0, h). Its ready bit is set by its pack: the first source is packed before
    the first region, the others as trailing steps of the first regions.
  - **K(s)**: every segment's decoded index keys [0, top). Ready after the decodes' region.
  - **T(s)**: every segment's tails, out of band: sent whole by the tails region's launch.

  Deadline slots are 2k for H / K and 2k + 1 for T. Strict table order means no lookahead past a deadline.
- **Pacing.** There is one engine launch per gather-hide region: attention phases, decodes, top-k, tails. The STOP
  word is written after the region's compute and its trailing packs; a started quantum always completes (quantum
  ~60 us, GATHER_ENGINE_QUANTUM_US). Back-off is supported (GATHER_ENGINE_BACKOFF) but off: the decodes' region is not
  slowed in the model (1M: 3.73 ms off, 3.72 on).
- **Fewer launches.** With GATHER_ENGINE_SKIP=est, a region launches the engine only while a host simulation of the
  walk (piece estimates in table order, up to the first piece not ready) still has work. At 131k this cuts 20 regions
  to 7 with the same exposure.
- **Drain.** At s's first reader (before the owned key finish, else at the table), a drain launch sends what the
  regions left of every slot up to s and waits for the slots' arrivals.
- **Why one launch a region, not one a chunk.** The MoE between the regions uses the whole grid, column 11 included,
  and the fabric, and it must not change (OV-103). A program on column 11 cannot stay resident across it. The walk
  instead resumes in the next region from the device cursors; there are no per-piece host launches.
- **Per chunk: engine or GH.1 (attempt 2).** The engine runs a chunk only when its longest segment history (the
  largest segment start, from the chunk header) is >= GATHER_ENGINE_MIN_HIST = 655360. Shorter chunks keep GH.1's plan.
  Both paths are built at warm-up (runners/adapter.compile runs the glued kinds the engine takes once more with the
  engine forced off), so the choice builds no program.
- **Stall group (attempt 2, DS41-440).** Inside an engine region the mesh's stall group is the compute sub-device
  only (GATHER_ENGINE_STALL=compute). Otherwise the engram worker's upload of a later layer's rows waits for every
  sub-device, and so the whole queue waits for the engine's walk.
- **Outputs are bit-identical**: 0 of 21 layer outputs differ off vs on at every cell (ge_output_mismatch = 0). At
  op level the engine's output equals the owned send's, byte for byte, on all 32 chips
  (tests/packed/test_gather_engine_op.py: drains, regions stopped at once or after a chain, back-off, a ready mask,
  both placements).

## 2. Per rung (gate A/B, one load; 20 unprofiled walls in ABBA order, 8 stamped runs, 4 rt-profiled runs a side)

Exposed is the stamped gather exposure on the worst chip, in ms: the regions' stalls plus the time past the compute's
end, plus the serial sends at the deadlines. Off is GH.1's plan, which also sends serially at its tables / indexers.
Stamped compute is the regions' own steps, summed over the common regions, worst chip, median (p90).

| rung | path on | wall off | wall on | wall gain | exposed off | exposed on | exposed gain | stamped compute off / on |
|---|---|---|---|---|---|---|---|---|
| 4x2k p131072 | GH.1 | 101.47 | 101.03 | +0.44 | 0.90 | 0.85 | +0.05 | 8.54 / 8.61 |
| 4x2k p262144 | GH.1 | 104.17 | 104.75 | -0.58 (noise: same path) | 1.22 | 1.22 | 0.00 | 10.40 / 11.04 |
| 4x2k p524288 | GH.1 | 112.25 | 112.52 | -0.27 (noise: same path) | 1.68 | 1.93 | -0.26 | 17.12 / 16.75 |
| 4x2k p786432 | engine | 120.44 | 119.66 | **+0.78** | 2.84 | 1.29 | **+1.55** | 22.21 / 21.33 |
| 4x2k p1024000 | engine | 127.10 | 124.97 | **+2.12** | 5.82 | 2.59 | **+3.22** | 25.71 / 25.15 |
| 4x1792s p786432 | engine | 122.22 | 121.56 | +0.66 | 3.55 | 1.28 | +2.27 | 22.65 / 22.05 |

ge_wall_worse = 0 and ge_compute_worse = 0. ge_output_mismatch = 0 (0 of 21 layers differ at every cell). No program
is built during the timed rounds. At 786k-1M the exposure by region type, off -> on (4x2k 1M): attention 3.01 -> 0.44,
decodes 0.17 -> 0.00, top-k 0.17 -> 0.06, tails 0.79 -> 0.07. The serial part that is left (1.5 -> 2.0 ms) is the
drains at the deadlines: source 2's history and keys at 1M are ~10 ms of sends against ~7.4 ms of compute before
layer 2 (GH.1 section 1), plus the key finishes.

Ladder (test_packed_walls, the gate's last run, the shipped defaults), tok/s:

| case | 51k | 131k | 139k | 262k | 524k | 786k | 1M |
|---|---|---|---|---|---|---|---|
| 4x2k | 80,789 | 81,029 | 80,949 | 77,502 | 72,240 | 67,591 | 65,016 |
| 4x1792s | 79,689 | 80,949 | 78,769 | 75,782 | 72,689 | 66,819 | 63,504 |

Compared with attempt 1's ladder: 4x2k 1M 65,588 and 786k 68,324; 4x1792s 1M 59,148 and 786k 65,852. No packed or
single path builds a program after warm-up (no_rebuild_pass_* = 1, program_builds_after_warmup_* = 0).

A second load (`orchestrator measure --task GE.1`, the same code, switch on) reproduced the gains:

| rung | wall gain | exposed gain |
|---|---|---|
| 4x2k 786k | +1.02 | +1.68 |
| 4x2k 1M | +0.78 | +3.32 |
| 4x1792s 786k | +0.31 | +2.28 |
| 131k / 262k / 524k (same path both sides) | -0.24 / +0.34 / -0.19 | -0.03 / +0.12 / +0.03 |

ge_compute_worse 0, ge_wall_worse 0, ge_output_mismatch 0. Run to run, the 1M wall gain was +0.41 (the check run
after the fix), +2.12 (the gate) and +0.78 (this run): about +1 ms with ~1 ms of noise. The 1M exposure drop
(~3.2 ms) was the same in every run.

### 2a. GATHER_ENGINE_MIN_HIST: the engine at every history (decision run, one load, before the DS41-440 fix)

| rung | wall gain (engine at every history) | exposed gain |
|---|---|---|
| 4x2k p131072 | -1.49 | +0.11 |
| 4x2k p262144 | -0.83 | +0.66 |
| 4x2k p524288 | +0.30 (noise) | +1.05 |
| 4x2k p786432 (attempt 1) | +0.86 | +1.57 |
| 4x2k p1024000 (attempt 1) | +1.61 | +3.11 |

The engine's host calls cost ~4.5-5 ms a chunk at 20 regions (section 6). Below ~500k GH.1 exposes too little for the
engine to pay that back. The default is 655360. A lower threshold (524288) is worth re-measuring now that DS41-440 is
fixed, since the decision run had its spikes.

## 3. Compute device time

The gated measure is the stamped compute (section 2). It shows no slowdown on the engine's cells: on - off is -0.88 /
-0.56 / -0.60 ms at 4x2k 786k / 4x2k 1M / 4x1792s 786k, with the packs excluded. Two effects show in the per-region
spans. The engine beside a region costs it ~+2-3 % (attention phases 2-7: 1.47-1.51 vs 1.43-1.47 ms). GH.1's plan
launches its pieces between the compute steps; a launch that waits for the previous piece stalls the compute, and
that stall is inside the region's span. The rt-profiled device ms (diagnostic, K-83: two sub-devices mis-booked) give on - off = +0.67 /
+0.43 / +1.38 ms on the same cells.

## 4. Placement: column 11 vs row 0 (tests/perf/test_gather_engine_ab.py::test_gather_engine_place)

Setup: one 1M slot's history piece (4 segments of 8 chips, 8192 rows of 320 B an owner, 81.3 MB a chip received).
The engine runs on col11 = (11, 0..8) or row0 = (0..8, 0); the stand-in compute runs on the complementary grid (col11:
11 x 10 from (0, 0); row0: rows 1-9, 12 x 9). Rate beside = the bytes sent before a STOP at the compute's end (all −
the timed drain of the rest at the alone rate) / the compute's span. The compute is ~0.6x the engine's alone span.
NoC: the engine's DRAM reads, NoC writes and fabric connection are all on RISCV_0 / NOC 0. The stand-ins' readers
are on NOC 0 and their writers / multicasts on NOC 1 (the ops' defaults).

| region type (stand-in) | col11: compute slowdown | col11: engine GB/s | row0: compute slowdown | row0: engine GB/s |
|---|---|---|---|---|
| alone (drain) | - | 30.9 (gate 3: 30.3) | - | 32.9 (gate 3: 32.3) |
| projections (2D-mcast matmul [2048, 4096] x [4096, 8192] bf8 HiFi2) | +0.109 ms (+6.0 %); gate 3 +7.6 % | 30.3; gate 3 29.6 | **not measurable** | - |
| attention + indexer (index top-k, topk_large_indices [32, 262144]) | +0.196 ms (+14.6 %); gate 3 +9.8 % | 30.6; gate 3 32.1 | +0.136 ms (+10.5 %); gate 3 +10.4 % | 31.5; gate 3 31.1 |
| index-key decode type (DRAM-bound eltwise, 128 MB in / out) | +1.090 ms (+68.2 %); gate 3 +68.9 % | 16.9; gate 3 16.6 | +1.056 ms (+64.7 %); gate 3 +65.2 % | 15.5; gate 3 15.7 |

- Row 0 is ~6 % faster alone and about the same beside the compute. The sends are bound by the fabric links, not by
  the NoC path to the Ethernet row (DS41-438). In the model the regions' exposure is a quantum each: the column suffices.
- Row 0 beside a projection cannot be measured, and row 0 cannot be used in the model. No matmul places its grid off
  (0, 0): neither stock 2D / 1D configs, grouped_matmul, nor the forks' max_grid. A 12 x 9 grid from row 1 needs a
  matmul with an offset start core. The MoE is not the obstacle (it would stay unchanged). Per the brief, this stops
  at the measurement: no re-tune, and the MoE is untouched.
- ge_region_types_measured = 2 (attention + indexer, the index-key decode type): projections x row 0 is the missing one.
  Owner decision: either accept the column (my recommendation) or ask for an offset-grid matmul fork to measure it.

## 5. Core map (agent rule 18)

| role | cores | matmul |
|---|---|---|
| engine home | (11, 0) | no |
| engine ports (4 directions x 2 links) | (11, 1..8) | no |
| signal (one-shot a word) | (0, 0) | no |
| region compute (sub-device 0) | 11 x 10 from (0, 0) | up to 110 at once |

## 6. Host cost a chunk (the engine's calls, gate 3's last timed round; ms (calls))

| rung | table build + write (init) | region launches | signals | sub-device load (+ stall group) / clear | drains |
|---|---|---|---|---|---|
| 4x2k 786k | 0.69 (of it the write 0.29) | 2.44 (20) | 0.65 (20) | 0.53 / 0.51 (20) | 0.36 (3) |
| 4x2k 1M | 0.80 (0.28) | 2.50 (20) | 0.69 (20) | 0.56 / 0.51 (20) | 0.37 (3) |

The engine's per-chunk choice is a comparison of the chunk header's starts against the setting: no measurable host
cost. GH.1's path launched ~25 owned sends a chunk at 1M (one 32-program op each) for the same regions.

## 7. Defaults and switches

- PACKED_GATHER_ENGINE=on; off = GH.1's plan, unchanged.
- GATHER_ENGINE_MIN_HIST=655360; 0 = the engine at every history.
- GATHER_ENGINE_STALL=compute; all = TT-Metal's default stall group.
- GATHER_ENGINE_SKIP=est.
- GATHER_ENGINE_QUANTUM_US=60: 30 collapses the rate (DS41-437); 120 is no better at 1M and worse at 786k.
- GATHER_ENGINE_BACKOFF=none.
- GATHER_ENGINE_PLACE=col11; row0 is bench only.

The engine is on by default: at 786k-1M exposed gathers and walls drop, and the stamped compute is not worse. Below
640k the chunk keeps GH.1's plan.

Next levers:
- Pipeline the port's sends across destinations, so a quantum carries no per-destination bubble (DS41-437).
- Fewer region launches (the host's ~0.2 ms a region).
- Hide more of source 2 at 1M (the MoE regions are closed by the owner).

## Re-run

    BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_engine_ab.py
    (decision run) the same with GE_CELLS=lanes4x2k_p131072,lanes4x2k_p262144,lanes4x2k_p524288 GE_PROF=0 GE_SKIP_PLACE=1 \
      GE_SIDES=off:PACKED_GATHER_ENGINE=off,on:PACKED_GATHER_ENGINE=on+GATHER_ENGINE_MIN_HIST=0
    (op level) scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v41_flash_d_p/tests/packed/test_gather_engine_op.py
