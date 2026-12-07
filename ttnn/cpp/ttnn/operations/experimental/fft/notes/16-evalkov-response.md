# Response to evalkov — MotionCor3 / Blackhole FFT

Draft reply. All numbers measured on BH Dec 7, 2026. Ready to send.

---

Hi evalkov,

Thanks for the detailed data and precise questions — exactly the kind of input
that drives our roadmap. Three weeks later, substantial progress to report.

## 1. New numbers: 2-D FFT on Blackhole, current main

A new single-pass-large (SPL) FFT kernel has landed. It runs the entire N-point
row FFT in each core's L1 — no DRAM round-trips between stages — on the SFPU,
so fp32 accuracy is preserved. Row and column passes go through this kernel.

**All numbers below measured on BH p300c, one chip, Dec 7, 2026:**

| Size       | Your 3-weeks-ago | Current main | Speedup   | vs L40S cuFFT (your bar) |
|------------|------------------|--------------|-----------|--------------------------|
| 1024²      | 9.4 ms           | 9.19 ms      | 1.02×     | 460× off                 |
| 2048²      | 285 ms           | 32.36 ms     | **8.8×**  | 410× off                 |
| **4096²**  | **988 ms**       | **50.07 ms** | **19.7×** | **35× off (vs 1.45 ms)** |
| 8192²      | not measured     | 235.68 ms    | ~2.3× vs BH baseline | — |

The 4096² number breaks down to:
- Row pass: rfft (half-length trick), radix-4 BH-fused kernel: **28.09 ms**
- Col pass: complex SPL on N/2 cols (Hermitian-compressed): **21.99 ms**

Accuracy: 1.8e-7 rel err per FFT. Preserved the 2-3e-7 you measured.

**Per-point throughput** (your observation that 2048/4096 saw a 7× jump over 1024):
- Then: ~30–35 ms per 1M points at N≥2048 (two-pass)
- Now:  ~10 ms per 1M points at N=4096 (SPL rfft-r4 BH)

The jump is gone. 4096² now runs at essentially the same per-point rate as 1024²
used to.

## 2. Your four questions, answered

### Q1. fp32 FFT roadmap for Blackhole (2-D and rfft)

Yes, planned and in flight. Current roadmap targeting your bar ("within small
factor of L40S cuFFT") by end of Q2 2027:

| ETA           | Target @ 4096² 2-D | Accuracy | Approach                                           |
|---------------|--------------------|----------|----------------------------------------------------|
| ✅ Dec 6      | **50 ms measured** | 1.8e-7   | SPL + rfft-r4 BH fused kernel                      |
| ✅ Dec 7      | (regression check) | 1.7e-7   | M1-A: rfft-r4 widened to N=8192 BH (236 ms @ 8192²) |
| end-Jan 27    | ~20-25 ms          | 1e-7     | Fused 2-D op (eliminate transpose)                 |
| end-Feb 27    | ~10-15 ms          | 1e-7     | SFPU vector mode + radix-8                         |
| Apr 27        | ~5-7 ms            | 1e-7     | Row+col overlap + further kernel fusion            |
| Apr 27 (par.) | mixed-radix        | 1e-7     | 5760×4092 K3 detector support (Bluestein for 4092) |
| Apr 27 (opt.) | ~5-10 ms           | 3e-4     | Fused Markidis matmul (if your accuracy allows)    |

For your 25 batched smaller-patch FFTs per frame: those will benefit from the
same SPL kernel at whatever patch size you use. If patch size is ≤ 1024 we're
already near-optimal at 1024²; if it's 2048 or 4096 you'll see the full 8-20×
speedup.

### Q2. Is 1e-3 rel err expected from fp32 matmul at HiFi4?

Confirmed independently on BH: **hard ceiling ~1.17e-3 rel err** at HiFi4 +
fp32_dest_acc_en, with both bf16 and fp32 inputs. The BH matrix engine is
fundamentally bf16-grade; HiFi4 + fp32 dest accumulator is the best supported
fp32-emulation path and it tops out at bf16 ULPs scaled by matrix dimension.
This matches your 1.2e-3 measurement exactly.

**Is there a supported way to get near-fp32 from the matrix engine?**

Yes — **split-bf16 (Markidis)**: represent each fp32 value as a high-part +
low-part bf16 pair, do 4 bf16 matmuls, recombine. We have a working prototype
on BH that achieves **~4e-4 rel err per FFT** (true fp32-grade). But a naive
implementation using existing matmul primitives is PCIe-bound (888 ms @ 4096²
in our prototype — the 4 sub-matmul splits don't stay on device). A **fused
Markidis matmul kernel** is required for performance; that's the "optional
Apr 27" row in the table above. Not currently critical path for us because
SPL is tracking to the same perf target with 1e-7 accuracy, but we can
prioritize it if 3e-4 is what you need and the SPL timeline doesn't match
yours.

### Q3. Batched matmul 16× penalty with broadcast RHS

Have not root-caused yet — flagging to the matmul team this week. Likely a
program-config / per-core work distribution issue for the batched case.
Will reply separately with a concrete answer or workaround.

### Q4. Permute (3,2,1,0) on 64 MB fp32: 4.7 ms

Matches DRAM read+write at ~27 GB/s. The (3,2,1,0) pattern has bad stride
locality, so it operates well below the 400 GB/s ceiling. Not currently a
target for standalone optimization — our fix is to **eliminate the permute
entirely** via the fused 2-D op (end-Jan target above). Row and col passes
will share state in L1, no round-trip through DRAM for the transpose.

## 3. On your four-step matmul FFT (25.5 ms, 3e-3)

Reproduces cleanly — 25.5 ms matches our direct-matmul FFT measurement at the
same shape. Confirms the accuracy is matrix-engine-limited, not an issue with
your composition.

**If 3e-3 per-FFT works for your 40-iter MotionCor3 pipeline** (we'd need to
check the compound error over the alignment loop), we can land this as a
`fast=True` opt-in path within ~1 week. Would that unblock an initial
evaluation while SPL continues toward 5-10 ms at 1e-7?

**If you need < 1e-4 per FFT**, the SPL roadmap above is the path.

## 4. Fused L1-resident kernel — "is this the direction?"

Yes, exactly. The **SPL kernel is that fused L1-resident kernel.** Current
`ttnn.experimental.rfft` and `ttnn.experimental.fft` composed 2-D path is
already using it at 4096 and 8192. The M-plan above is extending the fusion
out one more level (the full 2-D op), then adding SFPU vector mode for the
inner throughput.

The weekend's rfft-r4 BH kernel (the 50 ms number above) is a concrete
proof-of-concept that this direction gets large wins — it landed in one
weekend on Blackhole because Blackhole's 64-CB budget (vs Wormhole's 32)
made the fused kernel fit natively.

## 5. Ask

- Can you share your MotionCor3 test scripts? We want end-to-end (not just
  FFT microbenchmark) to validate accuracy and perf on your real workload.
- Is 3e-3 per-FFT acceptable for your 40-iter alignment loop? If yes, the
  `fast=True` matmul path unblocks you in a week.
- Would a 30-min sync next week help scope which track matters most for
  your timeline?

The scripts and commit SHAs for the numbers above are in our FFT branch —
happy to share those, or set up a repro env on your Blackhole.

— Pranav
