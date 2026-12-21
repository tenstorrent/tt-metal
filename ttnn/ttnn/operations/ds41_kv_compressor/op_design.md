# Operation Design: ds41_kv_compressor

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (DRAM gather → SFPU pool / RMSNorm / RoPE / bfp4 encode → two outputs) |
| Goal | One dispatch from DeepSeek-V4.1 compressor projection output `p` (fp32) to the bf16 latent and the 320-byte bfloat4_b row records, every rounding point exact (RNE). |
| Math | `x = bf16(pool(p))`, `latent = bf16(w · x · rsqrt(mean(x²)+eps))`, `ckv = rope64(latent)`, `ckv[valid:] = 0`, `records = encode_rows(ckv)` (eval/prompts/ds41_kv_compressor.txt "Math") |
| References | `eval/golden_tests/ds41_kv_compressor/{feature_spec,helpers}.py` (reference + checks); SFPLOAD / SFPTRANSP / SFPSHFT2 lane model `tt-isa-documentation/BlackholeA0/TensixTile/TensixCoprocessor/{SFPLOAD,SFPSTORE,SFPSHFT2}.md`, `WormholeB0/.../SFPTRANSP.md`; `ckernel_sfpu_exp.h:450` (`_sfpu_exp_fp32_accurate_`), `ckernel_sfpu_recip.h:20` (`sfpu_reciprocal_iter<2>`), `ckernel_sfpu_sqrt.h:28` (`_calculate_sqrt_body_<false,true>`), `ckernel_sfpu_conversions.h:30` (`float32_to_bf16_rne`) |

## Structure: `pipeline_spec.json`

| Perf case / regime | File | Sweep command |
|--------------------|------|---------------|
| ratio 2, rows 640 (perf focus) | `pipeline_spec.json` | `python3 .claude/tools/perf_calculator/pipeline_spec.py ttnn/ttnn/operations/ds41_kv_compressor/pipeline_spec.json --sweep` → **refused** ("norm_weight: shape not a whole number of tiles"; the 8-token unit is also sub-tile). Per the skill §4 the data-movement stage is ranked with `estimate.py` instead (below); compute has no estimate (custom SFPU chain), SOL + measurement only. |

## Bounds

| Bound | Value ns | Binding resource | Built by |
|-------|----------|------------------|----------|
| Speed of light (r2-640) | 6 110 | DRAM: 3.13 MB (p 2.62 MB, cos+sin 82 KB, latent 328 KB, records 102 KB) / 512 GB/s | `speed-of-light.md` |
| SOL r2-1024 / r1-640 / r1-1024 | 9 800 / 4 550 / 7 300 | DRAM bytes / 512 GB/s | same |
| Compute floor (r2-640) | ≈ 4 400 | SFPU: ≈ 5 120 lane-vectors × ≈150 instr / 130 cores / 1.35 GHz (unmeasured instruction count) | hand count |
| Roofline of this pipeline (r2-640) | ≈ 9 000 | p gather at 512 B / request on 80 cores = 8 741 ns (`estimate.py`, `dm_estimates.json` "chunk512_80c"); SFPU ≈ 10 k cycles per unit, one unit per core | estimate.py + hand count |
| Calculator estimate of chosen design | n/a | pipeline_spec refused (see above) | — |
| **Measured after Perf 3** | r2-640 **17 650**, r1-640 **14 050**, r2-1024 **29 600**, r1-1024 **22 800** | r2-640: gather ~7-9 µs (both DM RISCs) → last part's pool → norm → encode → records (both DM RISCs); 1024-row cells compute-bound on the 18 two-unit cores | same driver |
| **Measured (Verify, instrumented op)** | r2-640 **32 600**, r1-640 **24 800**, r2-1024 **49 700**, r1-1024 **36 600** | r2-640: read 11-15 µs → SFPU 10.6 µs (pool 6.6, encode 2.8, norm 1.2) → writer 5.2 µs, serial (one unit per core) | `--profile --no-py-zones`, test_ds41_kv_compressor_perf.py, median of calls 2-3 |

Read-schedule ranking (`estimate.py estimate`, phase "Planner", p of r2-640, 80 cores, NoC 0):

| Request | pass ns | binding |
|---------|---------|---------|
| 4096 B (whole tile) | 6 272 | NoC link |
| **512 B (half face, chosen)** | 8 741 | issue / latency |
| 256 B | 17 108 | issue |
| 64 B (one face row) | 67 319 | issue |

Whole-tile reads are 28% faster but force a unit of 32 tokens × all columns (RMS needs whole rows): 20 units for r2-640 → 20 busy cores and 4× the per-core SFPU time. The 512-B half-face gives 8-token units (80 for r2-640) with no cross-core combine; the gather cost is the price of spreading the SFPU work. Measured after Build (Verify, "Perf baseline").

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| ratio | int | derived | {1, 2} (p width 512 / 1024) | — | CT (`RATIO` define) |
| rows | int | derived | {256, 512, 640, 1024} | — | host (unit count) |
| valid | int | yes | 0 ≤ valid ≤ n | — | RT (writer) |
| eps | float | yes | > 0 (fp32 bits) | — | RT (compute) |
| bf16_rounding | str | no | "rne" | "rne" | host (validate) |
| compute_kernel_config | ComputeConfigDescriptor | no | HiFi2, fp32_dest_acc_en=True, approx False | `default_compute_kernel_config()` | CT |

## Tensors

### Input

| Property | p | norm_weight | cos / sin |
|----------|---|-------------|-----------|
| Shape | [1,1,rows,512·ratio] | [1,1,1,512] | [1,1,n,64] |
| Dtype | float32 | bfloat16 | bfloat16 |
| Layout | TILE | ROW_MAJOR | TILE |
| Memory | DRAM interleaved | DRAM interleaved | DRAM interleaved |

### Output

| Property | latent | records |
|----------|--------|---------|
| Shape | [1,1,n,512] | [1,1,n,320] |
| Dtype | bfloat16 | uint8 |
| Layout | TILE | ROW_MAJOR (one record per page) |
| Memory | DRAM interleaved | DRAM interleaved |

## Blocking Model

### Axes

| Axis | Character (+ reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|---------------------|-------------|---------------|-------------|-----------------|--------------|
| token t (p rows) | independent across groups (pairs 2j,2j+1 pool together; rows independent after) | `UNIT_TOKENS` | 8 (one 512-B half face of a fp32 tile) | host constant in program descriptor → CT arg | contiguous ranges of units over all grid cores (`ceil`) | knob-turn (16 = whole face, 1 KB reads; fewer units) |
| column c (512 / 1024) | dependent for RMS (row reduction), reuse-shared by nothing | whole row per unit (16 col tiles × 2 halves) | all | fixed by the math (RMS over the row) | not split (a split needs a cross-core RMS combine and cross-core record assembly) | scheme-change (rejected row below) |
| output row j | independent | derived: `UNIT_TOKENS / ratio` | 4 (r2) / 8 (r1) | derived | follows t | — |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_p_chunks | `P_DEPTH` (units) | 2 | reader gathers unit u+1 while compute runs u |
| cb_rope_tables | `P_DEPTH` | 2 | same |
| cb_latent_out | `OUT_DEPTH` (units) | 2 | writer scatters unit u while compute runs u+1 |
| cb_record_words | `OUT_DEPTH` | 2 | same |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DRAM read alignment 64 B (BH `NOC_DRAM_READ_ALIGNMENT_BYTES`) | gather granularity: src and dst offset equal mod 64 | p chunks 512 B at 512-aligned src/dst; cos/sin chunks 64 B (r2) / 256 B (r1) at matching offsets | wrong data / NoC sanitizer hang |
| DEST capacity, fp32, full sync | tiles live in one unit | 8 (r2: 4 kv + 4 gate inputs; r1: 4 x + W + cos + sin + factors) | overwrite of live data |
| SFPU lane model (4 rows × 8 even/odd cols per load) | unit layout | pool partners must share a lane → SFPTRANSP pass on inputs (r2) | wrong pairs |
| SFPLOAD 10-bit address | DEST address 0..1023 | 8 fp32 tiles × 64 = 512 | — |
| TRISC code size | SFPU code unrolling | loops over faces, unroll inner only | link error |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| R2: pair pool, 8-token units | built | p width == 1024 | 8 tokens × 1024 cols → 4 output rows × 512 | every byte of p, cos, sin read once; latent and records written once; w read once per core (1 KB × cores) | 16 tokens: 1 KB reads (fewer requests), half the units → worse balance (40 units for r2-640) |
| R1: no pool, 8-token units | built | p width == 512 | 8 tokens × 512 cols → 8 output rows × 512 | same minimum | same |
| Column split + cross-core RMS / record combine | rejected | — | (band, col group) | same DRAM, plus partial sums and exponent bytes over NoC with a rendezvous | superseded by the 8-token units: same balance (r2-640: 80 units vs 160 tile units on ≤130 cores) without any cross-core sync or determinism risk |
| 32-token units with whole-tile reads | rejected | — | 32 tokens × all cols | minimum, fastest reads | superseded: ≤ 32 busy cores, 4× per-core SFPU time > the 28% read saving |

### Traffic ranking

| Split | DRAM | Cross-core | Notes |
|-------|------|-----------|-------|
| token units (8 tokens, all cols) | minimum (+1 KB w per core) | none | chosen |
| token units (32 tokens) | minimum | none | ≤ 32 cores |
| column split (dependent axis) + combine | minimum | partial sums 128 B/row-band/core + exponent bytes + rendezvous | rejected above |

### Block schedule

```cpp
build_weight_tiles();                       // writer, once: w (1 KB) → W tiles in the unit's lane layout
for (unit = first; unit < first + count; ++unit) {
    gather_unit(unit);                      // reader: 64 (r2) / 32 (r1) chunks of 512 B + cos/sin chunks
    load_unit();                            // compute: copy 8 (r2) / 4 (r1) fp32 tiles into DEST (UnpackToDestFp32)
    pair_rows();                            // r2 only: SFPTRANSP each face so pool partners share a lane
    pool_round();                           // r2: softmax-2 pool + RNE → x;  r1: RNE → x
    row_factors();                          // Σx² per row (fp32, fixed order) → rsqrt(mean+eps) per row
    normalize();                            // latent = RNE(w · (x · f))
    unpair_rows();                          // r2 only: SFPTRANSP back so (row j, j+1) of a segment are adjacent
    encode_records();                       // RoPE on cols 448..511 + RNE → bfp4 RNE codes → nibble words + exponent
    pack_unit();                            // latent (bf16) + record words (uint32) → CBs
    scatter_unit(unit);                     // writer: latent chunks, 320-B records (rows ≥ valid: zeros)
}
```

One DEST acquire per unit (full sync, 8 fp32 tiles); every phase works on whole faces; inits once per kernel; one NoC barrier per unit on each dataflow side.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| full-sync DEST | unpack of unit u+1 and pack of u do not overlap the SFPU | half-sync with 4-tile phases (r1 fits; r2 would need a 2-pass pool) |
| 8-token unit | r2-1024 / r1-1024 give 128 units on ≤130 cores; per-unit SFPU time dominates | 16-token units (fewer, larger reads) or 4-token units (finer balance, smaller reads) |
| grid synchronization | n/a (no cross-core sync) | — |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| gather_unit p | fp32 tile faces | `noc_async_read` 512 B, src = p tile `(t/32)·W + c` + face offset, TensorAccessor page address | chunk (c, half) → unit tile c/4, face c%4, rows 8·half..+7; r2: kv tiles then gate tiles in DEST-slot order |
| gather_unit cos/sin | bf16 | r2: 64-B (2 rows) chunks; r1: 256-B (8 rows) | land at the lane positions of the RoPE columns (layout below) |
| build_weight_tiles | bf16 | writer reads w (1 KB) once, RISC-V copies 32-B rows into W tiles | persistent CB, popped at kernel end |
| compute | fp32 DEST | copy_tile (UnpackToDestFp32 for p), custom SFPU passes | see API mapping |
| scatter latent | bf16 tiles | r2: 64-B writes (2 rows), r1: 256-B writes (8 rows) | DRAM write alignment 16 B |
| scatter records | uint8 | writer assembles each 320-B record from the record-word tiles, one write per row | rows ≥ valid: a 320-B zero buffer |

### DEST lane layouts (dst index = 32·tile + 8·face + 2·rowgroup + parity)

R1 unit (tokens t0..t7 = output rows): tile i face F: rows 0-7 = col tile c = 4i+F cols 0-15 (rows = t0..t7), rows 8-15 = cols 16-31. RG0 = [a t0..t3], RG1 = [a t4..t7], RG2 = [b t0..t3], RG3 = [b t4..t7] (lane group = token).

R2 unit (tokens t0..t7 → rows j0..j3): DEST slots [K0,K1,G0,G1,K2,K3,G2,G3]. After `pair_rows` (SFPTRANSP: row 4k+g → 4g+k) face rows: RG0 = [a t0, a t4, b t0, b t4], RG1 = [a t1, a t5, b t1, b t5], RG2/RG3 = tokens 2,6 / 3,7 → pool(RG0,RG1) = [a j0, a j2, b j0, b j2], pool(RG2,RG3) = [a j1, a j3, b j1, b j3]. Pooled x of kv slot (4h+kt) face F → X_h (slot 4h) face 2kt+F/2, RG 2(F%2)+q. Row factors: FA = [f0,f2,f0,f2] (even RG), FB = [f1,f3,f1,f3] (odd RG), built with two SFPTRANSP. After `unpair_rows`: face F' of X_h (col tiles c = 8h+2F', c+1): rows (0,1) = c-left j0,j1; (2,3) = (c+1)-left j0,j1; (4,5) c-left j2,j3; (6,7) (c+1)-left j2,j3; rows 8-15 the same for the right halves.

Record words: per DEST face row (one 16-value bfp4 group), lane 0 = shared exponent E, lane 3 = nibble bytes 0-3, lane 7 = bytes 4-7 (little endian). Two unit tiles share one record tile: tile 2m → even columns, tile 2m+1 → odd columns (cols 0, 6, 14 / 1, 7, 15).

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | 8 consecutive tokens (r2: 4 output rows, r1: 8) × all columns |
| Grid | `device.compute_with_storage_grid_size()`, all cores, row-major; cores used = min(units, grid) |
| Per-core work | contiguous `[first, first+count)`; `count = units // cores` (+1 for the first `units % cores`) |
| Remainder | none inside a unit: rows ∈ {256,512,640,1024} are multiples of 8 (validated) |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| cb_p_chunks | 0 | 4096 | `P_DEPTH × TILES_IN` (TILES_IN = 8 r2 / 4 r1) | one unit spans all columns × 8 tokens; streams units | Float32 | reader | compute | per unit |
| cb_rope_tables | 1 | 2048 | `P_DEPTH × 2` | cos + sin of one unit (only the RoPE lanes filled) | Float16_b | reader | compute | per unit |
| cb_weight_tiles | 2 | 2048 | `W_TILES` (2 r2 / 4 r1) | w in the unit lane layout, all columns | Float16_b | writer | compute | whole kernel |
| cb_latent_out | 3 | 2048 | `OUT_DEPTH × X_TILES` (2 r2 / 4 r1) | one unit's latent | Float16_b | compute | writer | per unit |
| cb_record_words | 4 | 4096 | `OUT_DEPTH × R_TILES` (1 r2 / 2 r1) | one unit's record words | UInt32 | compute | writer | per unit |
| cb_writer_scratch | 5 | 1024 | 1 + ceil(ROWS_PER_UNIT·320/1024) + 1 | w raw (1 KB), record assembly (rows × 320 B), zero record | UInt8 | writer | writer (local scratch, never pushed) | whole kernel |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB | Output CB | CB state after |
|---|-----------------|-------------|---------|----------|-----------|----------------|
| 1 | gather_unit | 8 tok × all cols | raw NoC | DRAM | cb_p_chunks (TILES_IN), cb_rope_tables (2) | pushed |
| 2 | load_unit | TILES_IN fp32 tiles | copy_tile | cb_p_chunks | DEST 0..7 | popped after acquire section |
| 3-8 | pair/pool/factors/normalize/unpair/encode | unit in DEST | custom SFPU | DEST (+ W, cos, sin copied in) | DEST | — |
| 9 | pack_unit | X_TILES + R_TILES | pack_tile | DEST | cb_latent_out, cb_record_words | pushed |
| 10 | scatter_unit | unit | raw NoC | cb_latent_out, cb_record_words | DRAM | popped |

## API Mapping

| Block operation | Type | Function | File:Line | Args | Input CB | Output CB | Block knobs |
|-----------------|------|----------|-----------|------|----------|-----------|-------------|
| load_unit | helper (compute API) | `copy_tile` + `copy_tile_to_dst_init_short` | `tt_metal/hw/inc/api/compute/tile_move_copy.h` | unpack_to_dest_mode[cb_p_chunks] = UnpackToDestFp32 | cb_p_chunks | DEST | TILES_IN |
| pair_rows / unpair_rows | raw_api (sfpi) | `sfpi::subvec_transp` | `runtime/sfpi/include/sfpi_lib.h:1033` | 8 regs | DEST | DEST | — |
| pool_round | raw_api (sfpi) | Sleef `expf_u10` polynomial (in-kernel), `sfpu_reciprocal_iter<2>` + exact Dekker residual (correctly rounded e/s, 1/s), `float32_to_bf16_rne` | `ckernel_sfpu_recip.h:21`, `ckernel_sfpu_conversions.h:30` | — | DEST | DEST | — |
| row_factors | raw_api (sfpi) | `subvec_shflror1`, `subvec_transp`, `_calculate_sqrt_body_<false,true,false>` | `sfpi_lib.h:1073`, `ckernel_sfpu_sqrt.h:28` | constants via `sqrt_init` values | DEST | DEST scratch | — |
| normalize / encode_records | raw_api (sfpi) | lanewise mul, RNE, `exexp`, `exman`, `shft`, `subvec_shflror1` | `sfpi_lib.h` | — | DEST (+W, cos, sin) | DEST | — |
| pack_unit | helper (compute API) | `pack_tile`, `pack_reconfig_data_format` | `api/compute/pack.h` | — | DEST | cb_latent_out / cb_record_words | X_TILES, R_TILES |

Helpers considered and rejected (one entry, all raw rows): `ttnn/cpp/ttnn/kernel_lib/` offers reduce (`reduce_helpers_compute.hpp`), eltwise unary/binary chains (`eltwise/`), `sfpu_activation_helpers.hpp`. None expresses (a) a cross-lane SFPTRANSP row pairing, (b) an fp32 SFPU row reduction (the FPU reduce reads fp32 at TF32 — forbidden by the prompt's Rules), (c) software RNE to bf16 (the packer rounds ties away — forbidden), (d) bfp4 grid rounding with the host's 2^-126 threshold and nibble/exponent word assembly. The compute API `copy_tile` / `pack_tile` are used for the DEST moves.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation |
|------|-------------------|------------|
| fp32 p through srcA truncates to TF32 | x = bf16(pool(p)) needs full fp32 p | UnpackToDestFp32 on cb_p_chunks |
| packer rounding | prompt forbids packer RNE for steps 2-4 and for the bfp4 grid | every value is RNE-rounded in SFPU; latent packed only when already bf16; records are SFPU integer words packed as UInt32 (raw) |
| SFPSTORE of integer words | FP32 store mode may canonicalize bit patterns | store words as vUInt (INT32 store mode), CB format UInt32 |
| DRAM read alignment 64 | 32-B cos rows at odd offsets | r2 reads 2-row (64-B) cos/sin chunks, placed at matching offsets |
| determinism | multi-lane reductions | one core per row, fixed accumulation order |
| x = bf16(pool) flips | one fp32-ulp difference in the pooled value flips x's bf16 rounding (~1/65536); a flipped x moves the latent by 1-2 bf16 ulp, and the golden gate is max 1 ulp | the pool reproduces torch's CPU softmax bit for bit: torch = Sleef expf_u10 (FMA) + correctly rounded e/s (host check 100%); the SFPU version was validated against fma_model_bh (tt-isa-documentation, bit-exact SFPMAD model) on 2M samples: 100% equal pooled fp32. Device: latent diff fraction ~5e-6, all 1 ulp (RMSNorm sum order / rsqrt) |
| W build on the writer RISC | ~5 µs of RISC-V copies | compute waits for cb_weight_tiles only at its first use (after unit 0's pool), so the build overlaps the read + pool |
| zero rows | rows ≥ valid must be all-zero records, latent any | writer writes a zero record; valid is a runtime arg (no program per valid) |
| program cache | generic_op hashes CT args, not RT values | valid, eps, addresses are RT args |

## Design after the perf tournament (Perf 1-3)

The structure above holds (8-token units, one DEST section per unit, the same SFPU math and lane layouts).
What changed in the data movement and the schedule:

| Change | Where | Why (measured, changelog.md) |
|--------|-------|------------------------------|
| The writer (BRISC, NoC 1) gathers half of every unit's p col tiles into the slots the reader reserves; semaphore `SEM_GATHER` counts finished parts; the reader pushes | `ds41_gather.hpp`, reader, writer | the gather ran on one RISC / NoC (Perf 1: −13..−15% r2) |
| A unit is pushed in two parts (ratio 2: kv + gate col tiles 0-7, then 8-15; ratio 1: X0-X1, X2-X3); compute pools / rounds part 0 while part 1 arrives; each RISC walks its columns from a unit-dependent start (DRAM bank spread) | reader, compute | overlap + bank contention (Perf 1) |
| The latent is packed and pushed from a first commit (DEST released to the packer without clearing) before the encode; the record words are consumed by the reader (NCRISC), which assembles half the rows; the writer assembles the other half (`SEM_REC_READY` / `SEM_REC_DONE`) | compute, `ds41_records.hpp`, reader, writer | the latent writes and the record assembly were an exposed tail (Perf 2) |
| Compact W (each w vector once per lane: 1 W tile for ratio 2, 2 for ratio 1), one normalize pass; RNE / encode constants in the SFPU's programmable constant registers; interleaved pool / normalize chains (SFPMAD latency); encode = one SFPMAD per value | compute, writer | SFPU cycles (Perf 1-3) |

## L1 ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_p_chunks | P_DEPTH·TILES_IN = 16 (r2) / 8 (r1) | TILES_IN (one unit; pushed in NSPLIT = 2 parts) | {t: streams → 8 tokens/unit, c: spans → all, j: n/a} | Float32 (input dtype; exact fp32 into DEST) | reader (reserve / push; the writer fills half the bytes of each reserved slot and signals `SEM_GATHER`) | compute | per unit | double buffer (gather u+1 during compute u; also required by the writer's slot addressing: ≤ P_DEPTH units per core, asserted on the host); concurrent with every other CB |
| cb_rope_tables | P_DEPTH·2 = 4 | 2 | {t: streams, c: spans → 64 RoPE cols, j: spans → unit rows} | Float16_b (input dtype, exact) | reader | compute | per unit | double buffer; separate from cb_p_chunks: different page format |
| cb_weight_tiles | W_TILES = 1 (r2) / 2 (r1) | W_TILES | {t: n/a (resident), c: spans → all 512} | Float16_b (w is bf16) | writer | compute | whole kernel | resident; no disjoint-lifetime partner |
| cb_latent_out | OUT_DEPTH·X_TILES = 4 (r2) / 8 (r1) | X_TILES | {t: streams, c: spans, j: spans → unit rows} | Float16_b (output dtype; values already bf16) | compute | writer | per unit | double buffer; output format differs from cb_record_words |
| cb_record_words | OUT_DEPTH·R_TILES = 2 (r2) / 4 (r1) | R_TILES | {t: streams, c: spans → 32 groups, j: spans} | UInt32 (raw words) | compute | reader (wait / pop; the writer reads its half of the rows under `SEM_REC_READY` / `SEM_REC_DONE`, never pops) | per unit | double buffer; different format |
| cb_writer_scratch | 1 + ceil(ROWS_PER_UNIT·320/1024) + 1 = 4 (r2) / 5 (r1) | all | {j: spans → unit rows} | UInt8 | DM-local scratch (never pushed): w raw (writer), record rows (reader rows [0, R/2), writer rows [R/2, R): disjoint), zero record | — | whole kernel | one allocation for all three scratch uses; the two RISCs' record rows are disjoint |

Semaphores (local, per core, initial 0, reset to 0 by their last waiter): `SEM_GATHER`, `SEM_REC_READY`,
`SEM_REC_DONE`.
Symbols: TILES_IN ∈ {8, 4}, X_TILES ∈ {2, 4}, R_TILES ∈ {1, 2}, W_TILES ∈ {1, 2}, ROWS_PER_UNIT ∈ {4, 8}, P_DEPTH = OUT_DEPTH = 2, NSPLIT = 2 (ratio decides; validated).
Footprint r2: 16·4096 + 4·2048 + 1·2048 + 4·2048 + 2·4096 + 4·1024 = 65 536 + 8 192 + 2 048 + 8 192 + 8 192 + 4 096 = 96 256 B. r1: 8·4096 + 8 192 + 2·2048 + 8·2048 + 4·4096 + 5·1024 = 32 768 + 8 192 + 4 096 + 16 384 + 16 384 + 5 120 = 82 944 B. Both ≪ 1.4 MB.

Data-movement budget (r2-640): p 2.62 MB read once (half by each DM RISC, on both NoCs), cos+sin 82 KB once, w 1 KB × cores, latent 328 KB written once, records 102 KB once; no cross-core traffic. Cheapest-traffic split considered: the column split moves the same DRAM bytes plus a cross-core rendezvous, and the 32-token unit moves the same bytes in larger requests but idles ≥ 3/4 of the grid; the 8-token unit is the cheapest that fills the grid.
