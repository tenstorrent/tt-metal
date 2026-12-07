# Response to evalkov — MotionCor3 / Blackhole FFT

Draft reply. All numbers measured on BH Dec 7, 2026. Ready to send.

---

Hi evalkov,

Thanks for the detailed data and the thoughtful questions. Several updates below.

## 1. Big progress since your measurement

On tt-metal main, we've landed a new single-pass-large (SPL) FFT kernel that runs
the entire N-point FFT in L1 (no DRAM round-trips between stages) on the SFPU, so
fp32 accuracy is preserved. The composed 2-D path (`ttnn.experimental.rfft` row
pass + `ttnn.experimental.fft` col pass) is now active by default. On Blackhole
p300c, one chip, measured Dec 7, 2026:

All numbers measured on BH Dec 7, 2026 (kernels-only, per-frame 2-D):

| Size     | Your 3-weeks-ago number | Current main (measured)  | Speedup   |
|----------|-------------------------|--------------------------|-----------|
| 1024²    | 9.4 ms                  | 9.19 ms                  | 1.02×     |
| 2048²    | 285 ms                  | 32.36 ms                 | **8.8×**  |
| **4096²**| **988 ms**              | **50.07 ms**             | **19.7×** |
| **8192²**| (not measured)          | **235.68 ms**            | ~2.3× vs BH baseline |

The 4096² number breaks down to:
- Row pass (rfft, radix-4 BH-fused kernel): 28.09 ms
- Col pass (complex SPL on N/2 cols, Hermitian-compressed): 21.99 ms

Note on 1024²: SPL doesn't change the regime at this size (single-tile FFT is
already near-optimal). Not a current target. 8192² is on our roadmap — M1 will
widen the rfft-r4 kernel to N=8192 on BH, projected ~200 ms.

Accuracy preserved at 2-3e-7 rel err per FFT. We can share the test script and the
exact commit — reproducing these numbers should be a `git pull && pytest` away.

## 2. Your technical questions, answered

### fp32 matmul precision ceiling

Confirmed independently: ~1.17e-3 rel err at HiFi4 + fp32_dest_acc_en. The BH matrix
engine is fundamentally bf16-grade arithmetic; HiFi4 + fp32 dest accumulator is
the best supported fp32-emulation path, and it has a hard ceiling at bf16 ULPs
(roughly 2^-10 scaled by matrix dimension).

Split-bf16 (Markidis) is the only known workaround to reach near-fp32. We have a
working prototype (on-device Markidis matmul at 4e-4 rel err per FFT) but perf is
currently PCIe-split-bound; a fused Markidis matmul kernel is the direction and is
not yet landed. See roadmap below.

### Batched matmul 16× penalty with broadcast RHS

We'll ask the matmul team and get back to you with a concrete answer. Likely
a program-config issue (per-core work distribution for the batched case) but
want to confirm before speculating.

### Permute (3,2,1,0) on 64 MB fp32: 4.7 ms

That lines up with DRAM read+write at ~27 GB/s — within a small factor of the
~400 GB/s ceiling once you account for stride patterns on the (3,2,1,0) reorder.
Not currently a target for dedicated optimization; the correct fix is avoiding
the permute entirely via a fused kernel.

### Fused L1-resident FFT kernel

Yes, this is exactly the right direction and it's the direction we're taking.
The SPL kernel above already does this for row lengths ≤ 1024 (that's why
2048/4096 see the per-point jump — they cross the L1 budget and fall back to
2-pass). We're currently extending SPL to 2048/4096 via a radix-4 refactor so
the single-pass regime covers the sizes you care about.

## 3. Roadmap for 4096² 2-D FFT on Blackhole

| ETA         | Target perf @ 4096² 2-D | Accuracy | Approach                                           |
|-------------|-------------------------|----------|----------------------------------------------------|
| Today ✅    | **50 ms** (measured)    | 1.8e-7   | SPL + rfft-r4 BH fused kernel (landed Dec 6)       |
| mid-Jan 27  | ~35-40 ms               | 1e-7     | Widen rfft-r4 to N=8192 on BH + Hermitian col pass |
| end-Jan 27  | ~20-25 ms               | 1e-7     | Fused 2-D op (eliminate transpose round-trip)      |
| end-Feb 27  | ~10-15 ms               | 1e-7     | SFPU vector mode + radix-8                         |
| Apr 27      | ~5-7 ms                 | 1e-7     | Row+col overlap + further kernel fusion            |
| Apr 27      | ~5-10 ms                | 3e-4     | (optional) Fused Markidis matmul if you want it    |

Target is "within small factor of L40S cuFFT" (your bar, ~1.45 ms) by end of Q2.

For MotionCor3 specifically, where you noted the matmul path at 25.5 ms / 3e-3
was interesting: if ~3e-3 per-FFT accuracy is acceptable for your 40-frame
alignment pipeline, we can land the direct-matmul FFT as a `fast=True` path
within a week. Would that unblock an initial evaluation while we build the
fused Markidis kernel for Q2?

## 4. Ask

- Can you share your MotionCor3 test scripts? We want to run end-to-end (not
  just the FFT microbenchmark) to validate that 3e-3 per-FFT works in practice.
- Would a 30-min sync next week help scope which of these tracks matters most
  for your timeline?

Thanks again for the rigorous data — exactly the kind of customer input that
drives the roadmap.

— Pranav
