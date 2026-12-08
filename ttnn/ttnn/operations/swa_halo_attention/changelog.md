# swa_halo_attention changelog

## Phase 0 — fused halo exchange + window attention + ring update

- **SUPPORTED**: dtype bfloat16, ring_dtype bfloat8_b, fp32_dest_acc_en True (= TARGET). INPUT_TAGGERS {}, EXCLUSIONS [].
- **Design**: one generic_op dispatch over a MeshProgramDescriptor; per chip 116 worker cores (4 streams = kv group ×
  head half, bands of 2-3 query tiles), a ring core (old ring → bf16 scratch rows, then the bf8 ring write with a
  per-row merge), 2 fabric cores (ready handshake, the peer's halo / new-ring rows into its persistent DRAM scratch,
  arrived inc). All chunk geometry (runs, halo sources, masks, ring rows) is derived on the device from start / end.
- **Accuracy**: PCC 0.999998 over all 8 chips' real rows (composite: 0.999998); rel-RMS 0.0024; max abs 0.009; ring
  rows within one bf8 step, untouched rows bit-identical.
- **Golden**: 8/8 under `scripts/run_safe_pytest.sh` (golden cell, perf loose case, chunk sequence, back-to-back bit
  identity, trace replay with restaged scalars, 3 contract refusals). Under `eval/eval_test_runner.sh` 7/8: the trace
  replay test cannot capture because the runner's L1 profiler disables the program cache (harness issue).
- **Perf**: ~274-278 us per chip (device kernel duration, perf-focus case); SOL 57.9 us; composite 315-335 us.
- **Issues found and fixed during build**:
  - FABRIC_2D routes by (mesh id, chip id); a hop count sent every chip's packets to chip 0 (hang).
  - The bf8 packer rounds a 16-value group's max across the binade (1.99 → 2.0), coarsening the group to 2× the step;
    values are truncated to 6 fraction bits in DEST first (SFPU bitwise AND as a custom chain element).
  - The fabric write helper reuses one packet header and sends it with a non-blocking NoC write: flush after every
    write, or a packet can leave with the next packet's destination (intermittent wrong ring / halo rows).
- **Tests added**: `test_swa_halo_attention.py` (acceptance: 6 chunk geometries, a 3-call sequence, default config +
  refusals), `test_swa_halo_attention_precision_baseline.py`, `test_swa_halo_attention_perf.py`,
  `test_swa_halo_attention_debug.py`.

## Refinement 1 — Head-blocked window attention compute
- Date: 2026-12-08
- What was done: one QK matmul per query tile with M = 4 heads (cb_k stored [dt][row] so the window is a base offset
  of transposed tiles), softmax on [4 × 6] blocks (strided packs place the sink column), PV with M = 4 straight from
  the exp output (no copy), sink term accumulated into the row sum; HEADS_BLOCK knob. Found with per-kernel profiler
  zones that the ring core bound the op (277 us): full ring tiles are now written without read-modify-write and the
  partial-tile merge uses plain word copies.
- Calculator: opgraph Phase-0 estimate 97.8 us (tile math only, no per-call overhead) — the device was 278 us, so the
  graph's compute term was not the binder; the measured binder was the ring core.
- Measured: 278.4 → 197.6 us per chip (perf-focus case, max over chips).
- Accuracy achieved: PCC=0.999998 (all chips), ring rows within one bf8 step, on the acceptance chunks.
- Golden test progress: acceptance 8/8; golden slice not re-run (same paths covered by the acceptance chunks).
- Issues encountered: none.
- Tests added: none (per-kernel DeviceZoneScopedN zones kept in every kernel for profiling).

## Refinement 2 — Cheaper softmax passes
- Date: 2026-12-08
- What was done: measured two levers, kept neither. Fast exp: 160.0 us but PCC 0.99978 < 0.99999 (rejected). Scale
  folded into the mask chain: 194.2 us vs 197.6 (-1.7%, noise) with slightly lower precision (reverted).
- Accuracy achieved: unchanged (PCC 0.999998).
- Golden test progress: unchanged.
- Issues encountered: the exact fp32 exp is ~1240 cycles per tile (~66 us per call per core): inherent at HiFi4 /
  math_approx_mode=False.
- Tests added: none.

## Refinement 3 — Read each kv row once per kv group
- Date: 2026-12-08
- What was done: head-half core pairs share a band: the leader reads rows from DRAM / scratch and signals a ROWS
  semaphore on the follower per query tile; the follower NoC-copies the rows from the leader's L1 (cb_k / cb_v at the
  same addresses). Reader feeds K and q before V. New program semaphore SEM_ROWS.
- Calculator prediction: opgraph kv ×5 → ×2: 97.8 → 85.8 us (DRAM-bound model). Measured 197.6 → 198.0 us: the device
  is compute-bound (exp ~22 us, QK ~13 us per query tile), so the DRAM saving is absorbed. The calculator's compute
  term misses the per-tile exp and QK operand-reuse costs.
- Accuracy achieved: PCC=0.999998, ring rows exact, acceptance 8/8 (also --dev on first / SP-wrapped: watcher clean).
- Golden test progress: acceptance 8/8.
- Issues encountered: a CT-arg list edit silently missed (black-formatted list) — caught by the --dev watcher.
- Tests added: none.

## Refinement 4 — Hide the halo wait
- Date: 2026-12-08
- What was done: the shorter bands go to the first cores of each stream (the steady-state chunk's halo-dependent
  query tiles). Measured and dropped: q double-buffering, a two-call QK split. Whole-op ablation: DM floor 116 us.
- Measured: 198.0 → 192.8 us per chip (perf-focus case, median of max over 5 calls).
- Accuracy achieved: PCC=0.999998; acceptance 8/8.
- Golden test progress: 8/8 under run_safe_pytest.sh; eval runner 7/8 (trace replay: harness disables the program cache).
- Issues encountered: none in the op.
- Tests added: none.
