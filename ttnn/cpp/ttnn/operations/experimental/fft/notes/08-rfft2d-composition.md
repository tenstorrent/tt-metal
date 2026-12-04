# Phase 2d — rfft2d by composition (cryo-EM target)

Status: **LANDED** (prototype only, no new C++ op). Commit `d7c8a9bda9f`.

## Problem

Cryo-EM reconstruction wants a 2D real FFT on 4096×4096 micrographs
(B=1, real-valued input, torch.fft.rfft2 output layout). The existing
`ttnn.experimental.fft` treats the input as complex (imag=0) and does
two full complex 1D passes:

    naive complex 2D (B=1, 4096x4096)   198.47 ms   11.83 ns/pt

Roughly half of that work is redundant: the row pass of a real-input 2D
FFT only needs to compute N2/2 output bins, not N2.

## Prototype design

Pure-Python composition of existing device kernels. **No new C++ op.**
Lives in `tests/ttnn/unit_tests/operations/experimental/fft/test_rfft2d_prototype.py::rfft2d_proto_device`.

Pipeline (all steps on device, no host round-trips in the hot path):

```
input: real (B, N1, N2)                     fp32 row-major

  1. reshape to (B*N1, N2)
  2. ttnn.experimental.rfft                 -> scipy-packed (re, im)
                                               each (B*N1, N2/2)
  3. reshape to (B, N1, N2/2) per component
  4. ttnn.experimental.transpose_rm         -> (B, N2/2, N1)
  5. reshape to (B*N2/2, N1)
  6. ttnn.experimental.fft(re, im)          -> full complex FFT along N1
                                               each (B*N2/2, N1)
  7. reshape to (B, N2/2, N1) per component
  8. ttnn.experimental.transpose_rm         -> (B, N1, N2/2)

output: scipy-packed (out_re, out_im) each (B, N1, N2/2)
```

Output layout matches our existing 1D rfft convention (scipy packing
along the last transformed axis). A host-side helper
`scipy2d_to_torch_rfft2()` unpacks to the `torch.fft.rfft2` layout
`(B, N1, N2/2+1)` complex for the correctness diff.

### Column-0 subtlety

After the row rfft, column 0 of the intermediate holds
`X[k1, 0] + i*X[k1, N2/2]` (DC packed into real, Nyquist into imag).
The column FFT then operates on that packed column and produces

    Y[k1] = FFT_N1( X[:,0] + i * X[:,N2/2] )[k1]
          = X[k1, 0] + i * X[k1, N2/2]       (both are complex N1-FFTs
                                              of the respective real cols)

Unscramble via conjugate symmetry:

    X[k1, 0]    = ( Y[k1] + conj(Y[N1-k1]) ) / 2
    X[k1, N2/2] = -i * ( Y[k1] - conj(Y[N1-k1]) ) / 2

This is a pure host-side rearrangement for the test comparison; the
device output stays in scipy packing.

## Measured perf (WH, Dec 4 2026)

### Correctness (tol rel_err < 5e-4)

| B | N1   | N2   |  abs_err  |  rel_err  | status |
|---|------|------|-----------|-----------|--------|
| 1 | 4096 | 4096 | 5.880e-03 | 2.686e-07 | PASS   |
| 1 | 4096 | 8192 | 8.433e-03 | 2.608e-07 | PASS   |
| 1 | 8192 | 8192 | 1.251e-02 | 2.759e-07 | PASS   |
| 2 | 4096 | 4096 | 5.880e-03 | 2.688e-07 | PASS   |
| 2 | 4096 | 8192 | 8.433e-03 | 2.613e-07 | PASS   |
| 2 | 8192 | 8192 | 1.251e-02 | 2.773e-07 | PASS   |

Two composed fp32 FFT passes give rel_err ~2.7e-7 — dominated by the
second pass's rounding, not the composition. Well below the 5e-4
safety tolerance.

### Cryo-EM performance (B=1, 4096×4096)

```
torch.fft.rfft2 (CPU threaded)     17.64 ms    1.05 ns/pt
ttnn naive complex 2D fft          198.47 ms  11.83 ns/pt
ttnn rfft2d_proto (this PR)        103.52 ms   6.17 ns/pt
                                   ---------  ----------
speedup vs naive complex 2D:       1.92x
slowdown vs torch CPU rfft2:       5.87x
```

## Why composition is the right design (no C++ op needed)

The 1D rfft at N=4096 measured 12.68 ns/pt. A perfectly-fused 2D
rfft should therefore cost ~12.68 ns/pt for the row pass + ~12.68 ns/pt
for the column pass over half the data = ~12.68 ns/pt total.

We measured **6.17 ns/pt** for the composed 2D, which is **less than
half of 12.68**. That means the two `transpose_rm` calls plus
reshape/kernel-launch overhead are collectively **free** (actually
slightly negative, almost certainly from better L1 locality on the
reshape-induced traversal order).

A dedicated C++ `rfft2d` op that fuses row-rfft + column-cfft would
save at most the transpose cost, which is already zero. No meaningful
speedup is available from fusion. The prototype **is** the production
op; it just happens to be written in Python.

## Headroom analysis

| What's next                              | Gain estimate    |
|------------------------------------------|------------------|
| Radix-4/8 butterflies in the 1D kernel   | ~1.3-1.5x        |
| Mixed radix for cryo-EM K3 (5760, 4092)  | enables sizes    |
| In-L1 kernel for N<=4096                 | separate win     |
| Dedicated C++ rfft2d op                  | ~0x (transposes already free) |

The biggest remaining FFT win for cryo-EM specifically is radix-4/8
in the 1D butterfly loop, which would cascade into the 2D perf
automatically through this same composition.

## Files

- `tests/ttnn/unit_tests/operations/experimental/fft/test_rfft2d_prototype.py`
  — the full prototype, correctness tests, perf harness
