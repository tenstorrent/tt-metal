# llk_lib/vec/log.h: how its coefficients were derived and checked

- `sfpu_model.py`: the Blackhole SFPU MAD, bit for bit, from tt-isa-documentation `VectorUnitMAD.md` (numpy).
- `log_model.py`: the log body as `log.h` writes it (integer range reduction around sqrt(2)/2, Q(f) by Horner, the
  two final MADs) on that model; `fit()` is a Lawson minimax of Q's relative error.
- `refit.py`: `design(degree, n16)`: the top `n16` coefficients rounded to fp16 (one SFPLOADI each), the rest refit.
- `eval_coeffs.py <degree> <n16>`: FP32 / bf16-pack ULP on the ULP sweep's exact FP32 samples, every bf16 value and
  2.5M random FP32 values (needs the tt-llk test helpers on the path: `tests/python_tests`).
- `eval_low.py`: the low-degree sets (16-bit Dest, Fast).

Chosen: `python eval_coeffs.py 8 5` (32-bit Dest, Exact), `design(2, 3)` (16-bit Dest), `design(3, 4)` (Fast).
