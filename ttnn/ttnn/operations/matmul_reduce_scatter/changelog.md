# matmul_reduce_scatter — changelog

## Phase 0

- **SUPPORTED** (= TARGET): dtype {bfloat16, bfloat8_b}, weight_dtype {bfloat8_b}, layout TILE, alignment tile_aligned,
  cluster_axis 1, scatter_dim {-2, -1}, topology {Linear, Ring}, num_links 2. EXCLUSIONS: none.
- **Design**: one fused generic op. Two matmul lanes (core rectangles) compute the two halves of every owner block in
  transport order with a 2D multicast matmul (`ttnn.Mcast`, `matmul_block` helper, fp32 DEST); finished bf16 pieces are
  handed over in L1 to worker cores in the last grid column: one port per (direction, link) relays (fp32 add of its
  own partial + the arrival, fabric send in 7-tile packets into the downstream chip's scratch), one final per
  (lane, link) adds the last arrival(s) and writes the output. Ring = RingBalanced; Linear = the line schedule.
- **Golden**: 85/85; verify_supported: supported_pass 82, supported_fail 0, xfail_expected 0 (+3 regression tests
  pass). Runs under FABRIC_2D (2x2, G = 2 lines), FABRIC_2D_TORUS_X / _XY / 1D_RING (1x4 ring mock) and TORUS_XY (perf).
- **Precision** (worst device): PCC 0.999995-0.999996, rel RMS 0.0032-0.0035 (verification_report.md).
- **Fixed on the way**: Mcast attach must precede copying kernels into the program; `ttnn.Topology` is not bound when
  ttnn imports op packages (enum taken from `ttnn._ttnn.operations.ccl`); per-loop profiler zones overflowed the
  marker budget; worker gather barrier per core; residency vs K-block order; chunk rule (see verification_report.md).
- **Tests added**: acceptance (15 cells: 2x2 lines + 1x4 Ring/Linear, 5 shapes), precision baseline (3 cases),
  zone-profile bench (`test_matmul_reduce_scatter_perf_bench.py` + `tools/zones.py`).
- **Measured** (perf_measure.py, 5 experiments, fastest chip, us): o_proj DS-V3 242.0, GLM 232.0, K3.1 219.3,
  K3 (Linear) 309.0, KDA (Linear) 329.9, q_a -1 Ring 87.8 / Linear 102.5, q_a rows GLM 77.5 / K3.1 69.0, K3 FFN
  (Linear) 541.4, K3 FFN packed4 (Linear) 2905.5, GLM FFN 219.5 / packed2 412.2 / packed4 700.3, DFlash fc Ring 256.0,
  DSpark fc Linear 400.3, MiMo o_proj 181.1, MiMo MLP down 241.0.
- **A human must change**: nothing. (`conftest.py` uses the golden suite's fabric-mesh fixtures instead of the
  single-device `use_module_device` hook: a multi-chip op needs a fabric mesh.)

## Coverage gaps

None in TARGET: every SUPPORTED cell passes. Outside TARGET (not required): cluster_axis 0 is implemented but refused
by SUPPORTED (untested on this box: the 2x2 mesh's axis 0 has G = 2); non-tile-aligned shapes are refused.

## Perf candidates

Breakdown (zones, chip 0, us after launch; `generated/solo_perf/breakdown_stage3.txt`): the matmul phase ends at
~205-217 (o_proj), ~218-244 (DFlash fc), ~51-85 (q_a rows), ~138-155 (MiMo o_proj); the workers finish 25-40 us
after the last matmul piece.

1. **Split the matmul reader: W path on the writer RISC (BRISC, NoC1)** — the ttnn 2D-mcast layout (in0 on NCRISC,
   in1 on BRISC). Today one NCRISC serializes the A and W DRAM reads and both multicasts per piece; where P is small
   the reader, not the FPU, sets the pace (DFlash: matmul phase ~214 us vs ~64 us of math; MiMo ~2x). Headroom:
   up to ~2x of the matmul phase on reader-bound cases. **Calculator**: not modelled (RISC split of one core's
   reader); estimate from the zones.
2. **Worker tail** — the last relay + final add + write of the own block take 25-40 us after the matmul. Levers:
   more finals per lane (spare strip cells), finer chunks on the last step only, lane balance (P 4 vs 5). Headroom
   10-15 % on o_proj-class cases.
3. **Line schedule** — Linear cases run 1.4x their Ring counterparts (K3 o_proj 309 vs 219). The busiest link carries
   G-1 blocks; order / chunking of the line ends. Headroom up to ~25 % on the 5 Linear cases.
4. **Port placement under the Ethernet cores** (fabric rule 6) — ports sit in the last column today. Small (< 5 %)
   unless the links bind (DFlash).

## Perf 1

**Reference** (op unchanged since the Stage 3 breakdown; `perf_measure.py`, 5 experiments, fastest chip, us; full
table in `## Phase 0` "Measured"): DS-V3 o_proj 242.0, DFlash fc Ring 256.0, GLM q_a rows 77.5, MiMo o_proj 181.1,
K3 o_proj Linear 309.0, GLM FFN packed4 700.3.
**Breakdown** (`generated/solo_perf/breakdown_stage3.txt`): matmul phase (reader + matmul) ends ~205-217 us (o_proj),
~218-244 (DFlash), ~51-85 (q_a rows), ~138-155 (MiMo); worker tail 25-40 us after it. Ranked: (1) matmul reader
(reader-bound where P is small: DFlash 214 us phase vs ~64 us of math), (2) worker tail, (3) Line schedule.
**Portfolio** (3 ideas, each a perf-part-optimizer in `perf_experiments/<slug>/`, measured with eval.ccl_perf, 5
experiments, fastest chip, base and variant back to back in one session):

| Idea | Kind | Verdict | Before -> after (us) | Domain |
|------|------|---------|----------------------|--------|
| `mm_reader_split`: W DRAM read + multicast on the matmul writer RISC (BRISC, NoC1) | local (matmul reader) | **loss** | o_proj 241.8 -> 363.3 (+50%); DFlash 256.0 -> 255.6 (flat); MiMo 181.2 -> 189.1; q_a rows 77.4 -> 74.8; Linear -2 205.6 -> 223.8 | the writer then sits in W barriers / multicast handshakes and stops publishing pieces; not graduated |
| `worker_tail`: the final's arrival DRAM reads moved from its reader (NCRISC, beside the own-tile gather) to its writer (BRISC, NoC1), one batch ahead | OVERLAP (post-exchange chain) | **win** | o_proj 242.4 -> 230.7; MiMo 181.3 -> 174.0; GLM FFN 218.7 -> 206.6; K3 o_proj Linear 310.4 -> 296.2; q_a rows 77.6 -> 73.9; DSpark 404.5 -> 390.3 | everywhere (Ring, Linear, both dims); ablations: no output writes / no add = unchanged, no arrival reads = 15 -> 9-10 us per final item |
| `line_schedule`: Line pieces ordered by a per-piece lock-step simulation that alternates East / West port pieces (own block when no port piece is ready) | OVERLAP + TRANSPORT (line) | **win** | K3 o_proj 308.4 -> 276.2; DSpark 400.3 -> 334.9; K3 q_a 102.5 -> 93.3; KDA 329.4 -> 299.6; K3 FFN flat | every Line case; Ring untouched; deadlock-free by step induction; host check that each receiver stream matches its sender's order |

**Graduated**: `worker_tail` and `line_schedule` (independent: final writer/reader vs host schedule), each as the one
path (the old final-reader arrival path and the depth-sorted line order are gone).

**Whole op after Perf 1** (perf_measure.py, 18 cases, 5 experiments, fastest chip, us; before -> after):
DS-V3 o_proj 242.0 -> 230.8, GLM o_proj 232.0 -> 219.9, K3.1 o_proj 219.3 -> 208.9, K3 o_proj (L) 309.0 -> 264.7,
KDA o_proj (L) 329.9 -> 286.8, q_a -1 Ring 87.8 -> 87.7 (flat), q_a -1 (L) 102.5 -> 92.3, GLM q_a rows 77.5 -> 73.7,
K3.1 q_a rows 69.0 -> 66.5, K3 FFN (L) 541.4 -> 515.3, K3 FFN packed4 (L) 2905.5 -> 2809.4, GLM FFN 219.5 -> 207.6,
packed2 412.2 -> 385.9, packed4 700.3 -> 650.0, DFlash fc 256.0 -> 247.4, DSpark fc (L) 400.3 -> 323.3,
MiMo o_proj 181.1 -> 173.9, MiMo MLP down 241.0 -> 236.4. No case regressed.
**Guard**: golden 85/85 (`generated/solo_golden/matmul_reduce_scatter/perf1`), acceptance 15/15.
**Calculator**: the graduated levers are a RISC re-assignment and a schedule order (not modelled by estimate.py /
opgraph.py); no dm_estimates entry.

### Helper bypasses — none

## Perf 2

**Reference** (= Perf 1's whole-op result, same build, `perf_measure.py`, 5 experiments, fastest chip, us): DS-V3 o_proj
230.8, DFlash fc 247.4, MiMo MLP down 236.4, GLM FFN 207.6, K3 o_proj (L) 264.7, GLM q_a rows 73.7.
**Breakdown** (`generated/solo_perf/breakdown_perf2.txt`, zones chip 0): matmul phase ends ~205-213 (o_proj), ~219-235
(DFlash), ~212-223 (MiMo MLP); finals end 20-30 us later. Per-piece reader zones on DFlash (temporary): W-line sender
DRAM read barrier 0.9 us, W multicast (handshake) 2.8 us, CB reserve wait 2.9 us per piece; 24 pieces ~9 us each vs
2.7 us of math — the resident-A re-push is ordered before the W load in each K-block, so the reader cannot prefetch
the next piece's W under the current piece's matmul.

**Portfolio** (2 ideas, perf-part-optimizer each, eval.ccl_perf 5 experiments, fastest chip, base and variants back to
back in one session):

| Idea | Kind | Verdict | Before -> after (us) | Domain / evidence |
|------|------|---------|----------------------|-------------------|
| `w_prefetch`: per K-block do the W read + multicast before the (resident) A re-push, so the next piece's W loads under the current matmul; variants W_DEPTH 3 and "W first only when A resident and W streamed" | local (matmul reader) | **null** (small loss) | DFlash 247.3 -> 252.2 (+2.0 %, all variants); DFlash Linear 323.3 -> 326.7; o_proj 231.0 -> 231.5; K3 FFN 515.3 -> 508.5 (s) / 521.3 (s3); MiMo MLP 235.8 -> 237.1 | the reader is not the pace setter: its 2.9 us reserve wait is back-pressure from the 2-slot handoff the workers drain |
| `final_gather`: coalesced whole-run reads + two read batches in flight (transaction ids) in the final's own-tile gather; variant with 8-packet batches | OVERLAP (post-exchange chain) | **null** (small loss) | o_proj 230.8 -> 231.9 / 235.0; MiMo o_proj 173.8 -> 174.3 / 177.9; GLM FFN 206.4 -> 207.3 / 211.3; K3 o_proj (L) 265.1 -> 266.7 / 269.5 | per-item zones: each final piece is ready only after the previous gather (2 handoff slots); an item moves ~100 tiles in ~10 us through reader + add + writer — the per-core chain throughput binds, not the read pattern |

**Graduated**: nothing. All ideas measured; 0 graduated, 2 null. **Op unchanged** (Perf 1's numbers stand: DS-V3
o_proj 230.8 us fastest chip, DFlash fc 247.4, MiMo MLP down 236.4).
**Guard**: op unchanged since Perf 1's golden 85/85; final golden below.
**Next levers (for a later run)**: the worker chain throughput (~10 tiles/us per worker core) back-pressures the
matmul through the 2-slot handoff on every case: (1) split each link's share over 2 worker cores (ports and finals),
(2) a 3-slot handoff, (3) workers on idle matmul-grid cells for the last step. The Ring per-hop relay cost is not
dominant (ports finish before the matmul's last piece), so the direct-send fallback is not indicated.

### Helper bypasses — none
