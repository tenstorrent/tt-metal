# Notes 15 — Markidis-3 on Blackhole: 4-Week Plan to Beat CPU

**Created:** 2026-12-06 02:00 IST (end of BH baseline session)
**Status:** Plan locked, execution starts Monday 2026-12-07
**Goal:** Land ≤ 10 ms per 4096² FFT on Blackhole → beats 12-thread desktop CPU
**Current:** 61 ms on BH, 86 ms on WH

---

## The three numbers that forced this plan

Session on 2026-12-05/06 produced four BH measurements that collapsed the strategic picture:

| Measurement | Result | Implication |
|---|---|---|
| ✅ SPL correctness N=2048, N=4096 on BH | PASSED | One-line arch gate was the only blocker; kernels portable |
| ✅ rfft2d_proto perf B=1 N=4096² on BH | **61.44 ms** (vs 86 WH) | Free 1.40× from silicon, but still 4× slower than CPU |
| ✅ r4 vs r2 on BH at N=2048 | r4 wins 1.30× (vs 1.25× WH) | SFPU optimizations still valid; rfft-r4 refactor still worth it |
| ✅ Batched perf B=8,16,40 | **per-FFT time is CONSTANT** (61 ms) | Batching does NOT amortize — we're compute-bound at B=1. Kills the "batch to beat CPU" plan. |

**Reference CPU bar (this BH host, 12-core, 6-thread torch):** 15 ms measured, ~7-10 ms projected at full 12-thread utilization. Matches evalkov's Ryzen 7 9700X 8-thread at 11.9 ms.

## Why no SFPU-only path beats CPU

| Lever | Lands at | vs CPU ~10 ms |
|---|---|---|
| BH today | 61 ms | 6× slower |
| + rfft-r4 refactor (CB blocker gone on BH) | ~43 ms | 4× slower |
| + fused 2D op (kill corner-turn) | ~28 ms | 2.8× slower |
| + r8 radix | ~22 ms | 2.2× slower |
| **SFPU ceiling (everything compounded)** | **~20 ms** | **2× slower** |

SFPU per-core is ~30 GFLOPS fp32. Matrix engine is ~1 TFLOPS fp32 on BH. **~30× arithmetic gap in the on-chip unit.** No amount of butterflies-on-SFPU closes this.

## The only path that wins

**Two levers compounded:**

### Lever 1: Markidis-3 matmul FFT (matrix engine, not SFPU)
- Replaces SFPU butterflies with K-rounds of matmul against pre-computed twiddle matrices
- BH matrix engine: ~1 TFLOPS/core fp32 × 32-140 cores = 30+ TFLOPS aggregate
- Accuracy half already proven: Nov 26 on BH, 3.13e-4 at K=32 (9.1× better than bf16)
- Host-estimated per-FFT: **15-25 ms**

### Lever 2: Fused 2D op (kill corner-turn)
- Current rfft2d_proto: 4 kernel launches + 2 DRAM round-trips for the transpose
- Fused: 2 launches, 0 DRAM corner-turn
- Profile data (notes/13) showed corner-turn = 15-25% of 61 ms
- Standalone: ~1.5-2× on top of whatever Markidis gives

**Combined (Markidis × fused-2D): ~15 ms / 1.75 ≈ 8-10 ms = beats CPU.**

## 4-week execution plan

### Week 1 — Markidis-3 standalone kernel on BH
- **Day 1 (Mon):** Pull Nov 26 Markidis code onto BH box, understand its structure
  - **TODO:** locate the Nov 26 code (likely Jupyter notebook or standalone .py)
  - Need: K-sweep script, accuracy harness, matmul tile layout
- **Day 2-3:** Scaffold `markidis_fft_factory.cpp` — new ttnn op, standalone, not wired into dispatch yet
- **Day 4:** Correctness test vs torch.fft.fft at N=4096 (target rel_err ≤ 1e-4)
- **Day 5:** First standalone perf measurement
  - **Go:** ≤ 25 ms → proceed to Week 2
  - **No-go:** > 40 ms → profile matmul utilization, pivot to SFPU ceiling plan (~20 ms)

### Week 2 — End-to-end integration
- **Day 1-2:** Wire Markidis into `ttnn.experimental.fft` dispatch (new `MarkidisFactory`, gated by env var)
- **Day 3:** Full 2D composition (rfft row + fft col both use Markidis)
- **Day 4:** `test_rfft2d_perf_cryoem` number on Markidis path
  - **Go:** ≤ 30 ms → proceed to Week 3
  - **Partial:** 30-40 ms → ship as intermediate milestone, continue tuning
- **Day 5:** Write-up: evalkov Q2 answered with real BH number

### Week 3 — Fused 2D op (kill corner-turn)
- **Day 1-2:** Design fused reader/writer that keeps data in L1 across row+column passes
- **Day 3-4:** Implement for Markidis path (easier than for SFPU path)
- **Day 5:** Measure
  - **Target:** ≤ 15 ms → within striking distance of CPU

### Week 4 — Tune to beat CPU
- K sweep (K=16, 32, 64) for perf/accuracy tradeoff
- Tile scheduling on matrix engine
- Multi-core scheduling across BH's 140-core grid
- **Final target: ≤ 10 ms = beats 12-thread CPU**

## Milestones for customer/mentor update

| Milestone | External claim | Internal signal |
|---|---|---|
| Week 1 end | — | Markidis works end-to-end on BH |
| Week 2 end | "ttnn.fft on BH: 25 ms per 4096² (2.4× faster than WH)" | Half the CPU gap closed |
| Week 3 end | "ttnn.fft on BH: 15 ms per 4096² (within factor of CPU)" | Parity in sight |
| Week 4 end | **"ttnn.fft on BH: ≤ 10 ms per 4096² — beats 12-thread CPU"** | **Ship to evalkov** |

## Risks and fallbacks

| Risk | Likelihood | Fallback |
|---|---|---|
| Markidis perf on BH is 35-40 ms, not 15-25 ms | 30% | Still 1.7× better than today, ship as-is; SFPU ceiling plan remains at ~20 ms as alternative |
| Matrix engine fp32 throughput disappoints | 20% | Pivot to bf16-split-twice (2× accuracy hit, still fast), or bf16 end-to-end |
| Fused 2D op is harder than estimated | 50% | Ship Markidis-only at 20-25 ms = **still crosses 2× slower threshold, defensible** |
| Nov 26 Markidis code is not reusable | 20% | 2 days to re-derive; blueprints exist in the Markidis-3 paper |

**Worst realistic outcome after 4 weeks:** ~20 ms per 4096² = 2× slower than CPU, 3× better than today. Still a shipping win.
**Best realistic outcome:** ~8 ms per 4096² = beats CPU by 1.25×. Shippable customer-facing claim.

## What this plan deliberately deprioritizes

- **rfft-r4 refactor on WH** — SFPU-path incremental optimization, ceiling too low. Mark the Phase 2f-A work as "shipped, done." Don't invest more.
- **K3 detector non-pow-2 (5760×4092)** — needed for alternate detector but doesn't move the 4096² CPU-gap number. Defer to Phase 3.
- **IFFT optimization** — critical if it's broken (MotionCor3 does fwd+inv per iter); should be checked for correctness only (Week 1 Day 1, 1 hour side-task) but not actively optimized this month.
- **8192² / 16384²** — correctness-only sweep in Week 4 as regression; no perf chase.

## Files that will land during this plan

- `device/markidis_fft_factory.{hpp,cpp}` — new factory
- `device/markidis_fft_program_spec.hpp` — CB layout for matmul path
- `device/kernels/compute/markidis_matmul_fft.cpp` — the new compute kernel
- `device/kernels/dataflow/markidis_{reader,writer}.cpp` — new DM kernels
- `tests/.../test_markidis_fft.py` — correctness + perf
- `notes/16-markidis-wk1.md` (and 17, 18, 19) — weekly progress notes

## Immediate action (Monday morning)

1. SSH to BH box
2. `cd /proj_sw/user_dev/pkorhale/fft_metal_clean && git pull`
3. Nov 26 Markidis code is at:
   ```
   /proj_sw/user_dev/pkorhale/fft_metal_clean/tests/ttnn/unit_tests/operations/experimental/fft/markidis_prototype/
   ```
   Files to review (in order):
   - `markidis_fft_sim.py` — host simulation, understand the algorithm
   - `markidis_precision_study.py` — K-sweep accuracy numbers from Nov 26
   - `markidis_matmul_device.py` — first attempt at putting matmul on device
   - `markidis_fft_benchmark.py` — benchmark harness
4. Start Week 1 Day 1

## Nov 26 measured numbers (from prior session, for reference)

- K=32: rel_err = 3.13e-04 (vs bf16's 2.86e-03 = **9.1× better**)
- K=64: likely 1.5e-04 (interpolated)
- K=128: likely 7e-05
- K=2048: 1.5e-03 (worse — overfits noise at high K)
- **Sweet spot: K=32-64** for perf/accuracy tradeoff
- Host-simulated end-to-end 4096² FFT: ~40 ms at ~1e-5 accuracy
  (device realization should be **2-4× faster** due to on-chip matrix engine vs host emulation)

---

*Sleep now. Tomorrow starts the real work.*
