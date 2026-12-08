# retile_face_regroup — change a TILE tensor's tile height by moving face-row runs, not by a round trip through row-major

**Problem type:** compute-bound: format conversion the math does not need  ·  **Concept(s):** (1) a tile-geometry change is a byte permutation of 32-byte face rows — gather the output tiles straight from the input tiles in the reader, no compute kernel; (2) issue one NoC read per *run* of consecutive face rows, and loop per run, not per face row
**Measured on:** BH p150b 11x10 = 110 Tensix cores, 1350 MHz (`bh-50-special-adamjanovic-for-reservation-188663`) ([`report_bh_p150b.md`](report_bh_p150b.md)) · WH B0 n150, 8×8 = 64 Tensix cores (`bgd-lab-22-special-adamjanovic-for-reservation-180289`) ([`report_wh_n150.md`](report_wh_n150.md)). Same verdicts on both boards.

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
A `Layout::TILE` tensor with `[th_in, 32]` tiles has to become the same data with `[th_out, 32]` tiles
(th ∈ {1, 2, 4, 8, 16, 32}). A `[th, 32]` bf16 tile is stored as faces of min(th, 16) rows × 16 columns — two side
by side for th ≤ 16, four for th = 32 — so one **face row** (16 elements, 32 bytes) is contiguous in every tile
shape, and every face row of an output tile is exactly one face row of an input tile. The obvious implementation —
untilize to sticks, tilize again — converts twice and moves every face row as its own 32-byte transfer.

## What this isolates — and how
- **Setup:** interleaved DRAM bf16 in and out, same logical [H, W]. Work unit = max(th_in, th_out) rows × CW ≤ 8
  tile-columns, units split contiguously over min(units, grid) Tensix cores. Every variant reads the unit's input
  tiles from DRAM into the same L1 staging buffer and writes the output tiles with the same writer.
- **Varied:** only the middle step.

| Variant | What it does |
|---|---|
| `via_row_major` *(baseline)* | un-face the staged tiles into row-major sticks (one 32 B L1-local NoC read per face row), then a compute kernel tilizes into `[th_out, 32]` tiles |
| `face_rows` | gather the output tiles straight from the staged input tiles, one 32 B L1-local NoC read per face row; no compute kernel |
| `runs` | the same gather, one read and one loop iteration per run of min(input face height, output face height) face rows — consecutive in both faces (16 ↔ 32: a whole 512 B face) |

## Measured result (median, per-launch latency; BH p150b N = 3, WH B0 n150 N = 5)

| [H, W] | th_in → th_out | Tensix cores | BH p150b via_row_major ns | BH p150b face_rows ns | BH p150b runs ns | BH p150b runs vs baseline | WH B0 n150 via_row_major ns | WH B0 n150 face_rows ns | WH B0 n150 runs ns | WH B0 n150 runs vs baseline |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [32, 64] | 16 → 32 | 1 | 4 125 | 4 107 | 1 121 | **3.68×** | 5 705 | 5 580 | 1 492 | **3.82×** |
| [32, 64] | 32 → 16 | 1 | 4 293 | 3 584 | 1 101 | **3.90×** | 5 809 | 4 845 | 1 480 | **3.92×** |
| [32, 256] | 16 → 32 | 1 | 12 063 | 14 124 | 2 197 | **5.49×** | 16 558 | 20 168 | 3 278 | **5.05×** |
| [32, 256] | 32 → 16 | 1 | 12 847 | 11 837 | 2 060 | **6.24×** | 17 361 | 16 623 | 2 955 | **5.88×** |
| [128, 512] | 16 → 32 | 8 | 12 265 | 14 312 | 2 380 | **5.15×** | 17 093 | 20 788 | 3 912 | **4.37×** |
| [32, 64] | 8 → 4 | 4 | 1 955 | 1 564 | 1 136 | 1.72× | 2 786 | 2 072 | 1 479 | 1.88× |
| [2048, 2048] | 16 → 32 | 110 BH / 64 WH | 68 843 | 82 360 | 40 359 | 1.71× | 134 068 | 173 651 | 91 730 | 1.46× |
| [2048, 2048] | 32 → 16 | 110 BH / 64 WH | 68 164 | 66 796 | 40 249 | 1.69× | 136 483 | 141 847 | 84 098 | 1.62× |
| [32, 64] | 1 → 32 | 1 | 5 805 | 5 420 | 5 388 | 1.08× | 8 056 | 7 663 | 7 668 | 1.05× |
| [32, 64] | 32 → 1 | 1 | 7 873 | 5 704 | 5 704 | 1.38× | 11 148 | 7 850 | 7 813 | 1.43× |
| [128, 512] | 1 → 32 | 8 | 18 384 | 18 821 | 18 821 | **0.98×** | 26 105 | 27 522 | 27 406 | **0.95×** |
| [2048, 2048] | 1 → 32 | 110 BH / 64 WH | 271 341 | 274 496 | 275 130 | 0.99× | 209 458 | 227 665 | 227 216 | 0.92× |

**Reading of the result:**
- **The cost is the reader's loop, not the bytes.** `face_rows` drops the compute kernel but keeps one 32 B read
  and one address computation per face row, and is no faster than the baseline (0.84–1.25× BH p150b, 0.77–1.34×
  WH B0 n150 outside 32 → 1). `runs` issues the same bytes as 4 reads per 32×32 tile (16 ↔ 32) and is 3.7–6.2×
  (BH p150b) / 3.8–5.9× (WH B0 n150) faster on 1–8 Tensix cores: ~512 RISC-V loop iterations per 8 tiles become 32.
- **It shrinks once DRAM sets the time:** full grid, [2048, 2048]: 1.69–1.71× on 110 Tensix cores (BH p150b),
  1.46–1.62× on 64 Tensix cores (WH B0 n150).
- **Runs of one face row (th = 1 or 2 on either side) do not get faster this way:** 1 → 32 is 32-byte runs
  whatever the loop — 0.98–1.08× BH p150b, 0.92–1.05× WH B0 n150. There the per-read issue cost is the stage to
  cut (fewer instructions per read, e.g. a NoC read state set once and reused), or the 32-byte gather has to move
  to where the runs are long. 32 → 1 gains 1.38× (BH p150b) / 1.43× (WH B0 n150), but `face_rows` gains the same, so
  that gain comes from dropping the baseline's row-major round trip, not from the runs.

## When it helps / when it does not
- **Helps:** both tile heights ≥ 8 rows per face (16 ↔ 32 on 1–8 Tensix cores: 3.7–6.2× BH p150b, 3.8–5.9×
  WH B0 n150; 8 → 4: 1.72× / 1.88×).
- **Does not help:** a side with 1- or 2-row tiles (runs of 32 B): 0.98–1.08× BH p150b, 0.92–1.05× WH B0 n150.
- **Smaller on a DRAM-bound full grid:** 1.69–1.71× BH p150b (110 Tensix cores), 1.46–1.62× WH B0 n150 (64).

Asserted by `test_retile_face_regroup_regimes` (via_row_major vs runs, interleaved A/B, median of 7 trials per
variant, both checked bit-exact first; the bound is derived from the value measured on the board the test runs on,
`perf_test_utils.check_regime`; logged only on any other board). Both columns are the min–max of the test's
median over 3 runs:

| Regime | [H, W], th_in → th_out | Tensix cores | BH p150b runs vs baseline | WH B0 n150 runs vs baseline |
|---|---|---:|---|---|
| helps | [32, 64], 32 → 16 | 1 | 3.95–4.00× | 3.78–3.93× |
| helps | [32, 256], 16 → 32 | 1 | 5.52–5.53× | 4.90–5.06× |
| helps | [128, 512], 16 → 32 | 8 | 5.11–5.14× | 4.41–4.50× |
| helps (whole grid) | [2048, 2048], 16 → 32 | 110 BH / 64 WH | 1.74× | 1.48× |
| does not help (1-row tiles) | [128, 512], 1 → 32 | 8 | 0.97–0.98× | 0.95–0.96× |
| does not help (1-row tiles, whole grid) | [2048, 2048], 1 → 32 | 110 BH / 64 WH | 0.97–0.99× | 0.92× |

## CLI
```bash
python -m ttnn.operations.examples.retile_face_regroup [--cells "H:W:th_in:th_out,..."] [--trials N] [--report PATH]
```
Correctness (every variant, bit-exact against the input):
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_retile_face_regroup.py -k correctness
```
Regimes (asserted on BH p150b and WH B0 n150):
```bash
scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_retile_face_regroup.py::test_retile_face_regroup_regimes
```
Sweep (regenerates `report_wh_n150.md` on WH B0 n150, N = 5; `report_bh_p150b.md` on BH p150b was written with
`RFR_TRIALS=3` and that path; `RFR_CELLS` is the `--cells` list):
```bash
RFR_SWEEPS=1 RFR_TRIALS=5 RFR_REPORT=ttnn/ttnn/operations/examples/retile_face_regroup/report_wh_n150.md \
    scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_retile_face_regroup.py::test_retile_face_regroup_device_perf
```

## Code
`program_descriptor_with_inline_kernels.py`: `_READER` mode 0 (un-face into sticks), mode 1 (one read per face row),
mode 2 (`run` = min of the two face heights, one read per run), `face_row_offset()` (byte offset of a tile-local row
and column half); `_COMPUTE` (baseline tilize into `[th_out, 32]` tiles, `TileDescriptor` on its CBs); `_WRITER`.
