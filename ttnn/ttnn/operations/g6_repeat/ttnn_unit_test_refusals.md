# g6_repeat: calls of ttnn.repeat in ttnn's own unit tests that g6_repeat refuses (run r19, native fallback off)

175 of 175 calls refused, 9 distinct reasons. Every one must be answered by g6_repeat itself, with ttnn.repeat's output (values, shape, padded shape, dtype, layout, memory config).

- 48x  ValueError: g6_repeat: input must have rank 4, got rank 1 (shape [1])
  form:

- 48x  ValueError: g6_repeat: input must have rank 4, got rank 1 (shape [2])
  form:

- 32x  ValueError: g6_repeat: input must have rank 4, got rank 2 (shape [2, 3])
  form:

- 16x  ValueError: g6_repeat: input shape must be (1, 1, 1, W), got (4, 16, 3, 1)
  form:

- 16x  ValueError: g6_repeat: reps [2, 3, 4, 5, 2] must have the rank of the input (4)
  form:

- 8x  ValueError: g6_repeat: input must have rank 4, got rank 5 (shape [4, 3, 1, 2, 2])
  form:

- 5x  ValueError: g6_repeat: input shape must be (1, 1, 1, W), got (1, 1, 256, 384)
  form:

- 1x  ValueError: g6_repeat: input shape must be (1, 1, 1, W), got (1, 1, 256, 512)
  form:

- 1x  ValueError: g6_repeat: input shape must be (1, 1, 1, W), got (1, 1, 1024, 512)
  form:

## After Refinement 1 (2026-12-03)

0 refused: every call above is answered by g6_repeat itself (no native fallback). Replayed by `tests/ttnn/unit_tests/operations/g6_repeat/test_g6_repeat_ttnn_calls.py`; ttnn's tests through `g6_repeat_shim_plugin.py`: 614 calls, 0 refusals.
