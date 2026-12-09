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
