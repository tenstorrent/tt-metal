# Golden / Test Review (Python test infrastructure)

**Scope:** apply this section only when the diff touches the Python test
infrastructure — `tests/python_tests/**`, golden/reference-model generators,
stimulus packers/unpackers, `conftest.py`, fixtures. For pure `.h`/`.cpp` kernel
diffs, ignore this file. This captures what the team flags in *test* code, which
the C++ rubric does not cover. A wrong golden is as bad as a wrong kernel — it
makes a broken kernel pass or a correct one fail.

## Reference-model (golden) correctness — the top concern

- **Replicate HW numerics, not ideal math.** The golden must model what the
  hardware actually does: math-fidelity mantissa truncation (each
  fidelity phase masks the operands' mantissas, `FP_FIDELITY_ITER_MASK` in
  `tests/python_tests/helpers/golden_generators.py`), the real format bit-widths (TF32 is
  **19** bits, not 32; bfp8/bfp4 block exponent + mantissa), and `dest_acc`/fp32
  accumulation effects. A golden that ignores `math_fidelity` or `dest_acc` is
  wrong even if it looks mathematically correct.
- **The golden must vary with every parameter under test.** Flag a golden or
  `dtype` hardcoded to a single format (e.g. always `bfloat16`) while the test
  parametrizes over formats — the matrix is silently not being exercised, so the
  other formats are untested.
- **Comparison method must match the operation's accuracy contract.** Integer
  formats → **exact** comparison. Float formats → PCC with per-format
  `atol`/`rtol` by default, or a ULP budget (`passed_test(..., max_ulp=N)`, which
  replaces both the tolerance check and PCC) where the op promises one.
  `max_ulp=0` is a deliberate bit-exact check: don't ask to loosen it to PCC.
  Don't PCC-compare ints, and don't apply float tolerances to exact-int paths.
- **Tilization: the golden and the result must share a layout.** Input data is
  tilized and the golden usually is not. Flag a comparison whose golden and
  result are in different layouts. A tilized golden is right when the result is
  read back tiled (e.g. `test_matmul_unpack_tilize.py`), so don't flag that.

## Test structure & discipline

- **Skips must be minimal, explicit, and tracked.** Only skip genuinely
  unsupported / unimplemented / known-failing cases; make *what* is missing
  obvious (skip the specific case, not broadly) and link an issue to track it.
  Flag a broad or unexplained `skip`.
- **Parametrization must earn its keep.** Remove parametrization that always uses
  a single value; hardcode the single value in `test_config` instead of threading
  a one-value parameter through.
- **A test must actually assert.** Flag a test that computes results but never
  asserts against a golden/expected. Assert mailboxes/values individually so a
  failure says *which* one failed, not just "something".
- **Reuse the existing test, don't add a new file.** Prefer extending the
  existing test (e.g. add the new op/format to the existing list/parametrization)
  over creating a parallel test file.
- **DRY the golden.** Golden generation copy-pasted into a 2nd/3rd test should be
  factored into a shared generator/helper.

## Conventions (mirror the C++ side)

- **Enums over strings/booleans** — formats, math fidelity, reduce dim, pool
  type, dest-acc should be `Enum`/`IntEnum`, not string compares or bare `True`/
  `False` flags (a bare bool at the call site is unreadable).
- **Named constants, not magic numbers** — `2048`, `0x19FF4`, byte-size literals
  belong in named constants.
- **Unused / commented / debug code** — remove unused params, commented-out
  blocks, and `print` debug left in test code.
- **Unsupported-format awareness** — know what isn't supported per arch (e.g.
  `UInt32` is in the WH/BH format tables but not Quasar's; some formats aren't in
  the test infra yet). Check the per-arch tables in
  `tests/python_tests/helpers/format_config.py` and the op's own support before
  calling a format unsupported, and track a real gap with an issue rather than a
  silent skip.
</content>
