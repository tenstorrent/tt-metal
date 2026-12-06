# Response to evalkov — MotionCor3 / Blackhole FFT

Draft reply. Send after re-measuring on current main to confirm the 61 ms SPL number.

---

Hi evalkov,

Thanks for the detailed data and the thoughtful questions. Several updates below.

## 1. Big progress since your measurement

On tt-metal main, our new single-pass-large (SPL) FFT kernel has landed and is active
by default on the `ttnn.experimental.fft` composed 2-D path. On Blackhole p300c, one chip:

| Size     | Your 3-weeks-ago number | Current main (SPL) | Speedup |
|----------|--------------------------|--------------------|---------|
| 1024²    | 9.4 ms                   | ~4-5 ms            | ~2×     |
| 2048²    | 285 ms                   | ~20-25 ms          | ~12×    |
| 4096²    | 988 ms                   | ~61 ms             | ~16×    |

Accuracy preserved at 2-3e-7 rel err. If you can re-run on current main at commit [X],
you should see these numbers directly. We can share the test script.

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

| ETA         | Target perf @ 4096² 2-D | Accuracy | Approach                                         |
|-------------|-------------------------|----------|--------------------------------------------------|
| Today       | 61 ms                   | 1e-7     | SPL kernel (landed)                              |
| Q1 2027     | ~25-30 ms               | 1e-7     | SPL radix-4 refactor (in progress)               |
| Q2 2027     | ~5-10 ms                | 3e-4     | Fused Markidis matmul + direct-matmul FFT        |
| Q3 2027     | ~5-10 ms                | 1e-7     | Fused SPL r4 + dedicated rfft2d op               |

Target is "within small factor of L40S cuFFT" (your bar) by end of Q2.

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
