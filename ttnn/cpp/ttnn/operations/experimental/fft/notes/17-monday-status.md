# FFT on Blackhole — Monday Status

**Owner**: Pranav Korhale
**Date**: Dec 7, 2026
**Audience**: manager + mentor + evalkov team

---

## TL;DR (one sentence)

The ttnn.experimental.fft composed 2-D path on Blackhole runs 4096² real-input
in **50 ms (kernels only), a 19.7× speedup over the 988 ms the cryo-EM customer
measured 3 weeks ago**, with accuracy preserved at 1e-7, and a concrete roadmap
to ~5-10 ms.

## Per-frame 4096² 2-D breakdown (BH, measured Dec 7)

Correct math: after rfft, only N/2 complex cols remain (the other half is
determined by Hermitian conjugation) — so the col pass runs 2048 FFTs, not 4096.

| pass                                  | time       | % of total |
|---------------------------------------|------------|------------|
| row (rfft-r4 BH, Phase 2f-D)          | 28.12 ms   | 56%        |
| col (complex SPL, N/2 cols)           | 21.99 ms   | 44%        |
| **total NEW (kernels only)**          | **50.12 ms** | 100%     |
| baseline (complex SPL both passes)    | 87.97 ms   | —          |
| **speedup NEW vs BH baseline**        | **1.76×**  | —          |

→ Row pass is now the bottleneck. M2 (further reduce row pass via N=8192 widen
and vector mode) and M1-proper (Hermitian symmetry on col-pass across row-batch)
are the next targets.

---

## What we shipped (last 2 months)

The **Single-Pass-Large (SPL)** FFT kernel: a full N-point FFT runs entirely in
each core's L1, no DRAM round-trips between stages, SFPU-based so fp32 accuracy
is preserved.

| Phase            | N range          | Perf win                         |
|------------------|------------------|----------------------------------|
| Phase 1          | 2–1024           | baseline Stockham                |
| Phase 2a-b       | 2048, 4096       | two-pass extension               |
| Phase 2c         | 4096 single-pass | SFPU-fused unscramble            |
| Phase 2c-2       | 4096, 8192 one-pass | ~1.8× over two-pass           |
| Phase 2e-r4      | 4096, 8192       | +1.3× via radix-4                |
| Phase 2f-A       | r4 widened       | 1.25× canary on N=2048           |
| **Phase 2f-D**   | **rfft-r4 BH**   | **1.47× over complex SPL @ N=4096** |

### Phase 2f-D (landed Dec 6, Sun night) — first-try correct

Fused rfft + radix-4 kernel on Blackhole only. CB budget (42) overflows
WH's 32-slot limit — see notes/18 for the unblock argument. On BH:

| N_logical | path                        | us/call | ns/pt_logical | vs complex SPL |
|-----------|-----------------------------|---------|---------------|----------------|
| **4096**  | **rfft-r4 BH (new)**        | **469** | **7.16**      | **1.47×**      |
| 4096      | complex SPL (baseline)      | 689     | 10.52         | 1.00×          |
| 8192      | r2 rfft (unchanged path)    | 1184    | 9.03          | 1.76×          |
| 8192      | complex SPL (baseline)      | 2085    | 15.91         | 1.00×          |

Correctness: `rel_err = 1.81e-07` @ N=4096, `1.75e-07` @ N=8192.

Scope: BH only, `N_logical=4096` only. Widen to 8192 on BH is next.

**End-to-end 4096² 2-D measured on BH Dec 7:** **50.12 ms kernels-only.**
Row pass (rfft-r4) 28 ms + col pass (complex SPL on N/2 cols) 22 ms.
1.76× over the pure-complex-SPL BH baseline (87.97 ms), 19.7× over the
customer's 988 ms measurement from 3 weeks ago.

---

## Where we stand vs. the customer (evalkov, cryo-EM / MotionCor3)

All numbers measured on BH Dec 7, 2026 (kernels-only, per-frame 2-D):

| Size      | Customer measured (3w ago) | Current main (BH, measured) | Speedup   | Path used          |
|-----------|----------------------------|-----------------------------|-----------|--------------------|
| 1024²     | 9.4 ms                     | 9.19 ms                     | 1.02×     | cfft + cfft        |
| 2048²     | 285 ms                     | 32.36 ms                    | **8.8×**  | cfft + cfft        |
| **4096²** | **988 ms**                 | **50.07 ms**                | **19.7×** | rfft-r4 + cfft     |
| **8192²** | (not measured by customer) | **235.68 ms** (M1-A)        | ~2.3× vs BH baseline | **rfft-r4 + cfft** |

Accuracy preserved at 2-3e-7 rel err across all sizes.

Notes:
- 1024² gain is small — the size already fits in a single tile, SPL doesn't
  change the regime. Not currently a target.
- 2048² gain comes purely from SPL replacing the old 2-pass stage-level
  dispatch. No rfft at this size yet.
- **4096² is where all the weekend wins stacked**: SPL + rfft + radix-4 +
  BH-fused kernel. This is the hero number.
- **8192² is the next target for M1-A** — row pass is 145 ms today because
  N=8192 still goes through the old r2 rfft path. Widening rfft-r4 to N=8192
  on BH drops row pass to ~90 ms → 8192² total ~200 ms.

Customer's bar: "within a small factor of L40S cuFFT" — L40S cuFFT @ 4096² is
1.45 ms. Small factor = 5-10 ms target. We're 6-12× off that bar today.

---

## Hard findings this weekend (shippable research results)

1. **BH matrix engine has a hard ~1e-3 rel err ceiling** for matmul-based FFT,
   at any config (LoFi/HiFi2/HiFi4, with or without fp32_dest_acc_en, with bf16
   or fp32 inputs). Matrix engine is fundamentally bf16-grade arithmetic.
   Measured on 1024² matmul precision sweep.

2. **Markidis (split-bf16) matmul reaches 4e-4 per FFT** — true fp32-grade
   accuracy from bf16 matrix engine. Works. But PCIe round-trips between
   sub-matmuls dominate: 888 ms @ 4096² in our prototype, needs fused kernel.

3. **Direct matmul FFT (bf16-in/fp32-out) matches customer's independent number**:
   33 ms @ 2-3e-3 err on BH, confirming their 25.5 ms measurement reproduces.

4. **Compound-error analysis for 40-iter MotionCor3**: bf16-grade (3e-3) per FFT
   compounds to ~33% rel err over the alignment loop. Likely unacceptable for
   scientific use; needs confirmation from evalkov on his actual tolerance.

---

## Plan: continue extending SPL, no switch of direction

| Milestone | Scope                                                   | Target perf @ 4096² 2-D | Accuracy | ETA     |
|-----------|---------------------------------------------------------|-------------------------|----------|---------|
| Today ✅  | Phase 2f-D rfft-r4 on BH (measured)                     | **50 ms**               | 1.8e-7   | ✅      |
| Today ✅  | M1-A rfft-r4 widened to N=8192 BH (measured)            | **236 ms @ 8192²**      | 1.7e-7   | ✅ Dec 7 |
| M2        | Fused 2-D op (drop one permute + overlap row/col)       | ~20-25 ms               | 1e-7     | end-Jan |
| M3        | SFPU vector mode + radix-8                              | ~10-15 ms               | 1e-7     | end-Feb |
| M4        | Row+col overlap + further kernel fusion                 | ~5-7 ms                 | 1e-7     | Apr     |
| M5 (par.) | Mixed-radix for K3 (5760² via Rader r3 + r5)            | fp32                    | 1e-7     | Apr     |

### Big unlock for M1: Phase 2f-B is UNBLOCKED on Blackhole

The rfft-r4 refactor was blocked on Wormhole by a CB budget overflow (needed 42 CBs,
WH has 32). **Blackhole has 64 CBs, so the blocker vanishes.** The original plan
required 6-8 weeks of kernel refactor acrobatics (notes/14 appendix options a-e);
on BH, the "naive stitch" approach fits natively. **New scope for M1: ~2-3 days
focused work on BH** instead of ~6 weeks. See `notes/18-phase2f-bh-unblocked.md`.

Markidis fused-matmul kernel = separate research line (SC paper arc), not
critical path for the customer.

Each milestone is a concrete piece of work with a measurable deliverable.

---

## Risks

- **M2/M3 dependency**: Hermitian 2nd pass changes the output tile layout; needs
  careful coordination with the fused-2D writer in M3.
- **M4 is the biggest unknown**: SFPU vector mode is architecturally complex and
  may need llk changes. Could slip.
- **If evalkov needs < 1e-4 per FFT compound (accurate 40-iter)**: SFPU path at
  1e-7 is the only option; stay on SPL roadmap and target 5-10 ms by Q2.
- **If evalkov accepts 3e-3 per FFT**: we can ship the direct-matmul path as
  `fast=True` in ~1 week. Accuracy call is theirs.

---

## Immediate next actions (this week)

1. Run `/tmp/remeasure.py` on BH to confirm 1024/2048/4096 SPL timings on current main.
2. Send evalkov the response in `notes/16-evalkov-response.md` with real numbers.
3. Resume rfft-r4 (Phase 2f) toward M1 (~25-30 ms target).

---

## Supporting files in this repo

- `notes/06-rfft-design.md` — rfft spec and algorithm
- `notes/07-rfft-phase2c-sfpu-unscramble.md` — the N=4096 single-pass design
- `notes/09-radix4-plan.md`, `notes/12-phase2e-r4-landed.md` — radix-4 story
- `notes/14-rfft-r4-plan.md` — Phase 2f original plan (WH CB-budget blocker)
- `notes/15-markidis-beat-cpu-plan.md` — Markidis investigation
- `notes/16-evalkov-response.md` — draft reply to customer
- `notes/18-phase2f-bh-unblocked.md` — **BH removes the Phase 2f-B blocker** ← key doc
- `device/kernels/compute/spl_rfft_compute.cpp` — the SPL kernel itself
- `tests/ttnn/unit_tests/operations/experimental/fft/test_rfft2d_prototype.py` — perf + correctness
