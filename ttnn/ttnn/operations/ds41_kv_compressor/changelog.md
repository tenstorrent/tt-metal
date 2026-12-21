# ds41_kv_compressor — changelog

## Phase 0

- **SUPPORTED** = the whole TARGET: dtype float32, TILE, INTERLEAVED, DRAM, fp32_dest_acc_en True,
  bf16_rounding rne, tail {full, partial}, ratio {2, 1}, rows {256, 512, 640, 1024}. EXCLUSIONS = [].
- **Golden**: 41/41 passed; verify_supported: supported_pass 33, supported_fail 0, xfail_expected 0,
  xpass_drift 0, xfail_wrong_mode 0, 8 regression rows without axes (passed).
- **Precision** (test_ds41_kv_compressor_precision_baseline.py): PCC 0.999997, rel RMS 2.3e-3 (bf16 output
  rounding), max 1 bf16 ulp vs the reference latent, diff fraction 4e-6 – 1.5e-5, records byte-exact.
- **Design**: 8-token units (one 512-B half face per column segment) spread over the whole grid; SFPTRANSP pairs
  the pool's token rows in DEST; pool bit-exact with torch's CPU softmax (Sleef expf_u10 + correctly rounded
  division via an exact Dekker residual; validated against the bit-exact SFPMAD model fma_model_bh before
  porting); SFPU RNE to bf16 at steps 2-4; fp32 SFPU RMS sum; exact RoPE; bfp4 codes by the host rule
  (2^-126 threshold) assembled into nibble words in SFPU; the writer builds 320-B records.
- **Fixed on the way**: the first pool (accurate exp, reciprocal multiply) matched torch's pooled fp32 in only
  ~66% of values, so ~1 x per tensor flipped its bf16 rounding and showed as a 2-ulp latent value (r2-640
  failed the 1-ulp gate); compute waited for the writer's W tiles before loading unit 0 (~10 µs); volatile
  record assembly (1.2 µs/row).
- **Tests added**: test_ds41_kv_compressor.py (acceptance, 6 cases), ..._precision_baseline.py,
  ..._perf.py (perf driver for the four perf-focus cells).
- **Perf baseline** (device kernel ns, instrumented op): r2-640 32 600 (SOL 6 110), r1-640 24 800 (4 550),
  r2-1024 49 700 (9 800), r1-1024 36 600 (7 300).
- **Human action**: none. (FUSED_COMPRESSOR_SPEC.md §4 D2 says RoPE "as today's stock op"; the prompt overrides
  it with exact fp32 RoPE + one RNE, which is what the op and the golden reference do.)

## Coverage gaps

None: every TARGET cell is supported and passes.

## Perf candidates

Measured per-core phases (profile zones), r2-640 (one unit per core): read 11-15 µs → SFPU 10.6 µs (pool 6.6,
encode 2.8, norm 1.2) → writer 5.2 µs (latent 64×64-B writes 2.5, records 2.8), serial. r1-640: W build 7.7 µs
on the critical path (norm waits for it), encode 5.6, records 4.9. 1024-row cells: 128 units on 110 cores (18
cores run two units) and the reads of two units dominate (R-issue + barrier up to 23 µs).

1. **Overlap read and pool inside a unit; faster gather.** Push the unit in two halves (kv/gate col tiles 0-7,
   then 8-15) so pair_rows/pool of half 0 runs while half 1 arrives; issue the chunk reads alternately on NoC 0
   and NoC 1 from the reader; use the one-packet stateful read API. Headroom r2-640: up to ~6 µs (read hidden
   behind pool) plus the issue cost.
   **Calculator**: `estimate.py estimate` p gather 512 B / 80 cores: NoC 0 8 741 ns (measured 15 521 ns, reader
   max core); split NoC 6 248 ns (caveat: split-NoC on part of the grid measured 17-26% slower than estimated);
   rank: split ahead by 28% (beyond the 10% band, but measure against NoC 0 first). Roofline r2-640 ≈ 9 µs.
2. **W build off the critical path for ratio 1.** Replicated stores (each 32-B w slice is written 8× (r1) / 4×
   (r2): load once, store many) cut the RISC work ~4×; or build on the reader after its last issue. Headroom
   r1-640: ~5 µs (norm waits 3.8-7.3 µs for W).
3. **Writer tail.** Records: 0.6-0.7 µs/row of RISC-V assembly (r1 4.9 µs/unit); latent: 64 writes of 64 B
   (r2) at ~39 ns each. Options: let the SFPU emit exponent bytes pre-packed (4 per word) so the writer copies
   whole words; 128-B latent chunks (store j0..j3 of a segment adjacent); stateful write API. Headroom r2-640
   ~3 µs, r1-640 ~4 µs (all of it is after the last compute on a one-unit core).
4. **SFPU pool cost** (6.6 µs/unit, ~139 cycles per lane-vector). Trim: one Newton step before the exact
   correction (the Dekker step makes the result exact from a 1-ulp reciprocal), hoist constants, fewer DEST
   round-trips. Any change must keep the pooled fp32 bit-exact (re-run the fma_model_bh simulation). Headroom
   ~2 µs/unit.
5. **Balance for 1024 rows.** 128 units / 110 cores: split the 18 leftover units' work (e.g. 4-token tail units
   with 256-B reads, or column-halves of a unit on two cores is not possible: RMS needs whole rows).
   **Calculator**: 256-B reads 17 108 ns vs 512-B 8 741 ns on 80 cores (issue-bound) — a whole-op 4-token unit is
   ranked 2× behind; only the tail units should shrink. Headroom r2-1024 ~10-15 µs.
6. **DEST double buffering** (half-sync) to overlap unpack / pack with the SFPU: small (unpack ~0.8 µs, pack
   <0.5 µs per unit).

## Perf 1

**Reference** (op at 2ee98a7a0c2, instrumented, `--profile --no-py-zones`
tests/ttnn/unit_tests/operations/ds41_kv_compressor/test_ds41_kv_compressor_perf.py, median of calls 2-3,
DEVICE KERNEL DURATION): r2-640 **32 716**, r1-640 **24 893**, r2-1024 **49 561**, r1-1024 **36 654** ns.
Breakdown: the Verify breakdown (op unchanged since): r2-640 read 11-15 µs → SFPU 10.6 µs (pool 6.6, encode
2.8, norm 1.2) → writer 5.2 µs (latent 2.5, records 2.8); r1-640 W build 7.7 µs gates norm, encode 5.6,
records 4.9; 1024-row: 18 cores carry two units, reads of two units up to 23 µs.
Sweep (`estimate.py sweep`, phase "Perf 1", p gather 512 B / 80 cores): split NoC 6 248 ns (rank 1) vs current
NoC 0 8 741 ns vs NoC 1 12 123 ns.

Portfolio (5 perf-part-optimizer experiments, `perf_experiments/<slug>/`), verdicts (whole-op device ns, each
measured against the op in the subagent's own run):

| Idea | Verdict | Measured | Domain / notes |
|------|---------|----------|----------------|
| gather_split_noc: writer (BRISC, NoC 1) gathers half the p col tiles, semaphore to the reader | **WIN** | r2-640 32.4 → 28.1 µs (−13%), r2-1024 49.7 → 42.3 (−15%); r1 half share +4% while the W build sat on BRISC | all shapes; `count <= P_DEPTH` asserted on the host; same-RISC two-NoC variant lost (needs dynamic NoC mode, slows the writer); one-packet reads flat (latency/bandwidth-bound, not issue-bound) |
| half_unit_overlap: push the unit in two parts, pool part 0 while part 1 is in flight; rotated column walk (start at col u % p_wt to spread DRAM banks) | **WIN** | r2-640 −6.6%, r1-640 −4.5%, r2-1024 −5.6%, r1-1024 −2.5% (rotation alone −3..−4%) | all shapes; quarters and transaction-id variants slower |
| encode_sfpu_trim: q = RNE(|v| / 2^(E-129)) by one SFPMAD (add 2^(E-106)), nibbles of both parities at once, no v_if | **WIN** | encode 112 → 74 cycles / row group; r1-1024 −10%, r1-640 −8%, r2 −2..−4% | every finite input (E = 255 groups not reproduced: inf / NaN latents) |
| writer_tail: stateful one-packet latent writes, unrolled plain-load record assembly, W slices loaded once | **WIN** | −2.0 µs on all four cells (−4..−8%) | all shapes |
| pool_sfpu_trim: constants in vConstPrgm, setsgn, no -104 guard, normalized reciprocal | within noise | pool zone −6.4% (8880 → 8314 cycles / unit); whole op −1.1% / −1.6% alone, −2..−3% on top of the others | bit-exact (fma_model_bh, 4M samples); one-Newton-step variant rejected (0.09% not correctly rounded) |

Graduated: all five, as the op's one path (no carve-outs): the writer gathers half of every unit's p col tiles
(`p_wt // 2` for both ratios: ratio 1 measured 18.3 µs at 8 cols vs 18.5 at 4 vs 19.2 at 0 once the W build got
faster), two parts per unit, rotated walks, the new encode, the writer tail, the pool trim (kept on its
zone-level, bit-exact evidence; its whole-op effect is inside the noise band and is not claimed).
Whole op after (same driver, median of calls 2-3, two runs): r2-640 32 716 → **21 100** (−35%), r1-640
24 893 → **18 250** (−27%), r2-1024 49 561 → **33 600** (−32%), r1-1024 36 654 → **27 650** (−25%).
Golden 41/41, acceptance + precision tests green; every perf cell improved (guard set = the four cells).
Data movement: `estimate.py report` for the Perf 1 sweep: predicted best (split NoC) measured best; split
measured 10.7 µs read-alone vs 6.2 µs estimate (includes ~3-4 µs launch), NoC 0 14.9 vs 8.7.

### Helper bypasses

| helper | kind | what was missing / hard | helper ns | raw ns | site |
|--------|------|-------------------------|-----------|--------|------|
| kernel_lib eltwise / sfpu helpers | capability | no correctly rounded division, no Sleef-exact exp, no SFPMAD-based bfloat4_b rounding with the host's rules | n/a | pool 6 159 ns / unit, encode 74 cycles / row group | ds41_kv_compressor_compute.cpp pool_round, encode_iters |

## Perf 2

**Reference** (op at fcc9efdef95, same driver): r2-640 **20 900**, r1-640 **18 300**, r2-1024 **33 400**,
r1-1024 **27 600** ns.
Breakdown (zones, per core, max / avg): r2-640: gather W-gather 7.1 / 5.7 µs ∥ reader barrier 7.5 / 4.8 →
compute C-wait-in 8.9 / 6.6; pool 6.15 µs per unit (part 0 hidden behind part 1's read, part 1 ~3 µs exposed),
norm 1.24, encode 1.86; writer tail latent 1.33 + records 1.58. r1-640: gather ~4.7 µs, round 1.75, norm
3.0-4.1 (4 W copies + 4 normalize passes), encode 3.7, records 3.05. 1024-row cells: 18 cores carry two units
(pool 12.3 µs, gather 12.2 µs max). The gather reads 32 KB / core in ~7-8 µs (≈ 330 GB/s aggregate), within
~20% of the calculator's split-NoC estimate (6.25 µs) — ranked below the compute and tail items.

Portfolio (3 experiments) and verdicts:

| Idea | Verdict | Measured | Domain / notes |
|------|---------|----------|----------------|
| pool_latency: interleave independent chains (both parities through one Sleef stream; the two Dekker divisions interleaved; e / ws kept in LRegs) | **WIN** | C-pool 4148 → 3397 cycles / call (−18%); r2-640 21.1 → 20.0 µs (−5%), r2-1024 33.5 → 31.6 (−5.7%) | every ratio-2 shape; pure scheduling, byte-identical (no host check needed: SFPMAD operands and order unchanged) |
| tail_overlap: compute packs + pushes the latent from a first commit before the encode (pack without clearing DEST); the reader (NCRISC) consumes the record words and assembles half the rows, the writer the other half (semaphores) | **WIN** | r2-640 −7.8%, r1-640 −15.4%, r2-1024 −5.3%, r1-1024 −6.2% | every shape; even split measured best (both RISCs assembling at once slows each row 0.38 → 0.55 µs) |
| norm_encode_fusion → compact W (one w vector per lane once: W tiles halved), one normalize pass, RNE constants in vConstPrgm | **WIN (ratio 1)** | r1-640 −5.1%, r1-1024 −5.7%; ratio 2 −1.5 / −1.7% (noise) | every shape; the fusion proper was not built (estimated ~0.1 µs); building W early helps one-unit cores (−1.8%) but regresses two-unit cores (+2.4% r2-1024): not graduated |

Graduated: all three as the one path (records split `rows_per_unit // 2`, W tiles 1 / 2 per ratio). Raw LLK
admitted: `_llk_pack_dest_section_done_<..., clear_dest = false>` + `llk_math_wait_for_dest_available` (no
compute-API call releases a DEST section without clearing it; the early latent pack needs it; comment at
`pack_latent_early`).
Whole op after (two runs): r2-640 20 900 → **17 700** (−15%), r1-640 18 300 → **14 350** (−22%), r2-1024
33 400 → **29 900** (−10%), r1-1024 27 600 → **24 200** (−12%). Golden 41/41; acceptance + precision green;
all four perf cells improved.

### Helper bypasses

| helper | kind | what was missing / hard | helper ns | raw ns | site |
|--------|------|-------------------------|-----------|--------|------|
| `tile_regs_release` (compute API) | capability | releasing a DEST section to the packer without clearing DEST, so math can keep working on the packed tiles (pack the latent mid-section) | latent writes after the encode (exposed 0.9-1.3 µs) | overlapped with the encode | ds41_kv_compressor_compute.cpp `pack_latent_early` |
| kernel_lib SFPU helpers | capability | (as Perf 1) correctly rounded division / Sleef exp / interleaved chains | n/a | pool 3397 cycles / call | pool_round |

## Perf 3

**Reference** (op at 1d6574ce8b7): r2-640 **17 900**, r1-640 **14 350**, r2-1024 **30 050**, r1-1024 **23 970** ns.
Breakdown (zones, max / avg per core): r2-640: gather W-gather 7.2 / 5.6 µs ∥ reader R-barrier 7.8 / 4.9 →
C-wait-in 9.1 / 6.8; pool 5.0 µs per unit (last part ~2.5 exposed), norm 1.06, latent pack + writes overlapped
with the encode (1.87), then C-pack (record-word tile, UInt32) 1.8 µs, records 1.1 µs on each DM RISC.
r1-640: gather ~4.2, round 1.75, norm 1.8-2.7, encode 3.7, C-pack 3.6 µs (two record tiles), records 2.1 µs
per RISC. 1024-row cells: the 18 two-unit cores are compute-bound (two units of SFPU work after the first
gather).

Portfolio (3 experiments) and verdicts:

| Idea | Verdict | Measured | Domain / notes |
|------|---------|----------|----------------|
| record_pack: cut the 1.8 / 3.6 µs C-pack zone | **NULL** | the zone is the packer waiting for the encode; the real pack is 110-126 ns per unit, release 45-70 ns; reconfig hoist / no-clear release flat on all four cells | — (the remaining post-encode cost is the record assembly on the DM RISCs) |
| part_granularity: 4 parts, 3/4 + 1/4, 1/2 + 1/4 + 1/4, part order, cos/sin with part 0 | **NULL** (not graduated) | best: 1/2 + 1/4 + 1/4 on ratio 2: r2-640 −3.7% median of 3 runs but +1.3% in one run, r2-1024 −1.1%; every ratio-1 change +4..+19% | inside / at the edge of the noise band; would add a per-ratio part code to every kernel |
| encode_norm_trim2: encode masks + lane-0 test in vConstPrgm, `|v|` into the rounding MAD; ratio-1 round fused into the sum of squares; normalize with two vectors in flight | **WIN** | r1-1024 24 088 → 22 957 (−4.7%), r1-640 −2.9%, r2-1024 −1.6%, r2-640 −1.1% (flat) | every shape; byte-exact on adversarial encode tiles and 11 whole-op cases |

Graduated: encode_norm_trim2 (one path, the HEAD branches deleted). Whole op after (two runs, median of calls
2-3): r2-640 17 900 → **17 650** (flat), r1-640 14 350 → **14 050** (−2.1%), r2-1024 30 050 → **29 600**
(−1.5%), r1-1024 23 970 → **22 800** (−4.9%). No cell slower. Golden 41/41 (verify_supported: 33
supported_pass, 0 fail); acceptance + precision green.

### Helper bypasses — none
(no new bypass this round; the SFPU passes stay under the Perf 1 / Perf 2 entries)

## Tournament summary

| Cell | Verify baseline | Perf 1 | Perf 2 | Perf 3 | SOL | now / SOL |
|------|-----------------|--------|--------|--------|-----|-----------|
| r2-640 (focus) | 32 716 | 21 100 | 17 700 | 17 650 | 6 110 | 2.9× |
| r1-640 | 24 893 | 18 250 | 14 350 | 14 050 | 4 550 | 3.1× |
| r2-1024 | 49 561 | 33 600 | 29 900 | 29 600 | 9 800 | 3.0× |
| r1-1024 | 36 654 | 27 650 | 24 200 | 22 800 | 7 300 | 3.1× |

Next levers (not worked): the gather (~7-9 µs for 32 KB / core, ≈ 330 GB/s aggregate; DRAM SOL ~5 µs); the
1024-row cells' two-unit cores (18 of 110) are compute-bound — only SFPU speedups or a finer unit help; record
assembly on the DM RISCs (~1.1 µs r2 / 2.1 µs r1 per RISC) could shrink if the encode emitted words in record
byte order.
