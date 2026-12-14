# AutoFix: audit finding #10 — binary unbroadcast with no reduction dimensions

## Diagnosis

`was_broadcasted` treats a rank mismatch as broadcasting, but `unbroadcast_grad` can find no unequal right-aligned dimensions when the lower-rank operand only omits leading singleton axes. Passing that empty dimension vector to `ttnn::moreh_sum` means reduce every dimension, corrupting the gradient before it is reshaped.

## Fix

Treat an empty broadcast-dimension set as the identity operation. Only call `moreh_sum` when at least one extent was actually expanded, then retain the existing rank-restoring reshape.

## Regression coverage

The Add, Sub, and Mul broadcast-backward suites now include equal-volume rank-only promotion in both operand orders: `[1,1,32,32]` with `[32,32]`. These cases force both the `a` and `b` unbroadcast paths and check full numerical gradients after device readback.

## Verification

- Pre-commit: pending.
- Exabox `cpu_only` tt-train build: pending.
- Exabox TT-device regression: pending.
