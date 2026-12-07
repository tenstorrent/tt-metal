# IL.1 (perf): the indexer score's qk matmul at exact LoFi (INDEXER_QK_LOFI)

**Result.** The plain indexers' ring score now runs its qk matmul at LoFi with q in the FPU's srcA and the keys in
srcB. Every product is exact (K-30). The scores and the block maxes are **byte-identical to the HiFi2 path**: 0 bytes
differ at the op at 131072 and 1024000, and 0 of 21 layers differ at model level in all 16 cells.

The speed is IL.0's, within noise:

- Device span at 1M: -2..-3.5 % (5116-5145 vs 5232-5306 us a call).
- Device span at 131k: +0..+4 % (843-867 vs 828-839 us).
- Model, layers 0-20, device-clock end stamp at 1M: -0.14..-1.3 ms a chunk in 6 of 8 cells, +0.2 / +0.35 in the
  4x1792s pair.

So the HiFi2 accuracy now comes at LoFi speed. Against HiFi2 (RB.1) the gain is IL.0's: about -3.5..-4 ms of device
time a chunk at 1M.

The brief's estimate (-1.9 ms a call at 1M from the bf16 relu packs) did not materialize. At LoFi the unpacker is the
bound, not the packer. The bf16 relu pack gives no measurable speed-up (5115 vs 5116 us at 1M) and it moves bytes. So
the shipped `on` is the fp32 (byte-identical) form. `bf16` stays a value of the setting.

Bytes: identical to INDEXER_QK_FIDELITY=hifi2 by construction of the products and verified, op and model level.
Determinism holds.

## What changed

- **Fork** `ttnn.bringup.ds41.ring_indexer_score`: three options, all off by default (the default program is
  unchanged), all hashed, k chunk 32 only.
  - `qk_transposed`: the score is built as transposed tiles S^T = k q^T.
    - The matmul takes in0 = keys (srcB) and in1 = q (srcA). One DEST pass holds one key column x 4 heads (ct_dim).
    - The reader lays each q row out as [Dt][heads].
    - The reader expands each gate column into a tile's first row, for a row-broadcast MAC into DEST.
    - The causal masks are transposed.
    - Each masked fp32 S^T tile is copied once to a bf16 [q, k] tile. The unpacker transposes it into srcA, then a
      datacopy and a bf16 pack, which are the untilize's conversions. The block max and the untilize read that tile.
  - `qk_lofi`: only the qk matmul's LLK init / MOP runs at LoFi. The gate multiply keeps HiFi2.
  - `qk_bf16`: relu(q.k) is staged as bf16 tiles.
  - Native C++, no Python-built program. Core map unchanged: the score (matmul) cores stay within 11 x 10 = 110, the
    gather workers are past them (or absent with keys_gathered).
- **Model**: setting `INDEXER_QK_LOFI` (on / bf16 / off; call-time, `hooks.batch_call_settings` and
  `batch_call_apply`).
  - `TtIndexer.score_qk` passes the options; `score_ckc` uses ATTN_FIDELITY while the setting is on.
  - Every ring-score call site passes them: `TtIndexer.scores` and packed_glued's static and dynamic calls.
  - The candidate source and the re-index kinds are unchanged.

## Step 0: the FPU question before any kernel work

Probe: `tests/perf/test_il1_fpu_order_probe.py`, stock ttnn.matmul, bfp4 x bfp8, fp32 DEST.

- **Integer operands** (exact in both bfp orientations, sums up to 2^17): the new order at LoFi equals the old order at
  HiFi2, bit for bit, and both equal float64.
- **A power-of-two scale per 16-dim block** (exponent spread):
  - The new order at LoFi equals the new order at HiFi2, bit for bit.
  - The new order differs from the old one on 17347 of 262144 fp32 values (rel 3.3e-8). The new order is the closer
    one to float64: 9266 values off vs 18828.
  - The FPU's in-tile fp32 sum order follows the operand roles (DS41-543).
  - So bit identity with the old HiFi2 path holds after the bf16 output rounding (0 of 42M scores, fork test), not in
    fp32.

## Accuracy and bytes

- **Fork** (`tests/unit/test_qk_transposed.py`, on the 8x4 held mesh through `tests/perf/test_il1_fork_check.py`):
  - Cases: ratio 2 q 128, ratio 2 q 32, ratio 1 q 64; 4 starts; 32 chips.
  - qk_lofi equals HiFi2 in the transposed order, bit for bit.
  - Transposed vs the default call: 0 of 42M bf16 scores differ, with the same -inf positions.
  - The bf16 relu tiles stay within the per-head bf16 rounding of the fp32 path.
  - The block maxes equal torch's max of the written scores; nothing is written past kv_len.
  - Deterministic.
  - Refusals tested.
  - The default path is still exact: check_block_max_compute passed.
- **Op at the model's shapes** (`tests/perf/test_il1_qk_probe.py`, the dynamic glued call):

| | 131072 | 1024000 |
|---|---|---|
| on vs hifi2: score bytes differing | 0 / 570M | 0 / 4.2G |
| on vs hifi2: block-max bytes differing | - | 0 |
| top-512 vs native: hifi2 | 0.853 | 0.814 |
| top-512 vs native: on | 0.853 | 0.814 |
| top-512 vs native: IL.0 lofi | 0.849 | 0.813 |
| top-512 vs native: bf16 | 0.852 | 0.815 |
| top-512 limit | 0.587 | 0.497 |

- **Model** (`tests/perf/test_il1_model_probe.py` with IL1_OFF=hifi2; layers 0-20; 4x2k / 8x1k / 4x1792s / single;
  steady and resumed; 131072 / 1024000): 0 of 21 layers differ in all 16 cells, stress chunks 0, 0 program builds after
  warm-up.

## Speed

**Op.** Device span from the IZ.1 zones probe (ring form, slowest chip, median of 3 calls), and the host sync wall from
the op probe (keys_gathered form, median of 8):

| form | span 131072 (us) | span 1024000 (us) | sync wall 131072 (ms) | sync wall 1024000 (ms) |
|---|---|---|---|---|
| hifi2 | 926-932 | 6412-6413 | 1.168-1.174 | 9.80-9.87 |
| IL.0 lofi (committed) | 828-839 | 5228-5306 | 1.038-1.062 | 7.20 |
| on (transposed LoFi, fp32 relu) | 843-867 | 5116-5145 | 1.044-1.093 | 7.33-7.38 |
| bf16 (transposed LoFi, bf16 relu) | 838-859 | 5115-5126 | 1.029-1.083 | 7.18-7.22 |

The 1M sync wall reads +0.13 / +0.18 ms for on in two runs, against -2..-3.5 % in the device spans. The model's
device-clock stamps agree with the spans (below). The cause of the wall gap is not isolated: the keys_gathered form
runs the key multicast off, which the zones probe's ring form does not.

**Per phase**, cycles a score tile on the unpacker at 1M (known_issues_detail.md DS41-542):

| phase | IL.0 lofi | on | bf16 |
|---|---|---|---|
| qk matmul | 2921 | 2900 | 2878 |
| gate MAC | 1505 | 1558 | 1502 |
| key wait | 729 | 540 | 652 |
| loop | 6051 | 5860 | 5898 |

The packer's relu scope is a wait (2730 cycles, fp32 or bf16 alike).

**Model**, layers 0-20, 6 seeded rounds, on vs IL.0 lofi, one load. Sync wall and device-clock end stamp, in ms:

| cell | sync wall | device end stamp |
|---|---|---|
| 4x2k 1024000 steady | 107.50 -> 107.64 | 108.66 -> 108.52 |
| 4x2k 1024000 resumed | 106.82 -> 106.47 | 107.70 -> 107.45 |
| 8x1k 1024000 steady | 114.05 -> 113.81 | 115.36 -> 115.11 |
| 8x1k 1024000 resumed | 112.70 -> 112.49 | 114.03 -> 113.81 |
| 4x1792s 1024000 steady | 107.55 -> 107.86 | 108.68 -> 108.89 |
| 4x1792s 1024000 resumed | 107.13 -> 107.44 | 108.16 -> 108.51 |
| single 1024000 steady | 102.39 -> 101.35 | 103.41 -> 102.11 |
| single 1024000 resumed | 102.80 -> 102.30 | 103.28 -> 103.00 |

- At 131072 the cells are within +-0.3 ms, except 4x2k steady at -2.2.
- Back-to-back pairs are noisy, including the off side's own stall cluster (DS41-530).

**Ladder**, change on (`orchestrator measure --task IL.1 --part test`, the A/B's on side, one process) against
results/IL.0.json (committed plain LoFi) and results/RB.1.json (HiFi2). Back-to-back walls in ms; indexer = steady
device ms of the indexer section:

| cell | steady RB.1 / IL.0 / on | resumed b2b RB.1 / IL.0 / on | indexer RB.1 / IL.0 / on |
|---|---|---|---|
| 1x8k 1024000 | 111.0 / 103.5 / 104.4 | 113.8 / 114.7 / 105.0 | - |
| 4x2k 1024000 | 112.4 / 106.2 / 106.6 | 110.9 / 106.1 / 105.9 | 20.52 / 17.11 / 16.88 |
| 4x1792s 1024000 | 112.9 / 107.7 / 107.5 | 113.1 / 105.9 / 105.8 | 20.30 / 16.94 / 17.66 |
| 8x1k 1024000 | 116.3 / 110.8 / 111.1 | 118.4 / 108.7 / 109.0 | 20.34 / 17.24 / 16.99 |
| 1x8k 131072 | 89.5 / 87.9 / 88.4 | 91.0 / 90.8 / 87.6 | - |
| 4x2k 131072 | 89.4 / 90.5 / 89.8 | 92.9 / 95.3 / 86.3 | 3.67 / 3.42 / 3.42 |
| 4x1792s 131072 | 90.4 / 90.7 / 89.0 | 91.0 / 96.1 / 87.7 | 3.66 / 3.37 / 3.36 |
| 8x1k 131072 | 90.9 / 92.1 / 91.1 | 99.0 / 96.8 / 90.8 | 3.75 / 3.50 / 3.45 |
| single served 1024000 | 110.2 / 103.8 / 103.1 | 112.5 / 104.4 / 103.0 | 19.66 / 16.02 / 15.78 |
| single served 51200 | 88.8 / 88.2 / 87.9 | 92.9 / 93.6 / 89.4 | - |

- On vs IL.0: steady walls within -1.7..+0.9 ms, the indexer section within -0.24..+0.72 ms.
- The resumed back-to-back pairs read -0.1..-9.7 ms. Most of that is IL.0's own stall cluster (DS41-530), not this
  change.
- Every accuracy unit passed:
  - gate units: determinism (max abs diff 0), the 8192 reference, packed fast tier, deep sweep;
  - A/B on side: strict no-rebuild, 4 wall rungs, skip positions, served isolation.

## What would make it faster (next pick, not done)

The unpacker loads 160 tiles a score tile for 128 tile matmuls, ~18 cycles each. LoFi needs 16 cycles a tile matmul.

1. Two key columns a unit: k chunk 64, rt 2 x ct 2 heads a DEST pass, 128 unpacks instead of 160 (-20 % of the qk
   unpack).
2. A blocked row-broadcast gate MAC that loads each gate tile once for both columns. It needs a fork-local LLK.

IS.1 measured k chunk 64 slower at HiFi2. Estimated -0.5..-0.8 ms a call at 1M; it needs its own probe.

## Re-run

- FPU: `<resident submit> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_fpu_order_probe.py`
- Fork: `.../tests/perf/test_il1_fork_check.py` (held mesh, 0 loads).
- Op: `<walls env> IL1_N=8 .../tests/perf/test_il1_qk_probe.py`
- Model: `<walls env> IL1_OFF=hifi2 HS3_N=1 HS3_STRESS=2 .../tests/perf/test_il1_model_probe.py` (bytes), then
  `<walls env> HS3_N=6 HS3_STRESS=0 .../test_il1_model_probe.py` (vs IL.0).
- Zones: own open, safe runner: `IZ1_CASES=256@131072,256@1024000
  IZ1_VARIANTS=qc128,lofi+qc128,xt+qc128,xb+qc128,on+lofi+qc128,on+xt+qc128,on+xb+qc128 scripts/run_safe_pytest.sh
  --run-all models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_score_zones.py`
