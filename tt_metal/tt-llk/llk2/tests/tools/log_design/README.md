# llk_lib/vec/log.h: how its coefficients were derived and checked

- `sfpu_model.py`: the Blackhole SFPU MAD, bit for bit, from tt-isa-documentation `VectorUnitMAD.md` (numpy).
- `log_model.py`: the log body as `log.h` writes it (integer range reduction around sqrt(2)/2, Q(f) by Horner, the
  two final MADs) on that model; `fit()` is a Lawson minimax of Q's relative error.
- `refit.py`: `design(degree, n16)`: the top `n16` coefficients rounded to fp16 (one SFPLOADI each), the rest refit.
- `eval_coeffs.py <degree> <n16>`: FP32 / bf16-pack ULP on the ULP sweep's exact FP32 samples, every bf16 value and
  2.5M random FP32 values (needs the tt-llk test helpers on the path: `tests/python_tests`).
- `eval_low.py`: the low-degree sets (16-bit Dest, Fast).

- `pform16.py`: the 16-bit Dest form, ln(x) = q ln2 + P(-m) with q biased by 256 (one logical shift, one SFPCAST),
  the constant A0 = a0 - 256 ln2 searched so that ln(1) is exactly +0; checked against every positive normal bf16 with
  SFPSTORE's truncation.
- `fit32.py <degree> <n16> [split]`: the 32-bit Dest form refit for the split 0x3f350000 (one SFPLOADI).
- `tweak32.py`: small ULP nudges of c0..c2 so every positive normal FP16 and BF16 input and the ULP sweep's FP32
  samples stay within 1 FP32 ULP; `fp16chk.py [c0 .. c7]`: that check over the FP16 inputs alone.

Chosen: 32-bit Dest `python fit32.py 7 5`, then the `tweak32.py` nudge (c0 -0.5, c2 -0.25001510977745056);
16-bit Dest the `pform16.py` constants. The Fast form is the same body (log.h). The earlier `eval_coeffs.py 8 5`,
`design(2, 3)` and `design(3, 4)` sets are superseded.
