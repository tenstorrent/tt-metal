# g6_unsqueeze: calls of ttnn.unsqueeze in ttnn's own unit tests that g6_unsqueeze refuses (run r19, native fallback off)

6 of 14 calls refused, 3 distinct reasons. Every one must be answered by g6_unsqueeze itself, with ttnn.unsqueeze's output (values, shape, padded shape, dtype, layout, memory config).

- 4x  ExcludedCell: g6_unsqueeze: unsupported combination (refinement candidate): {'path': 'program', 'dtype': DataType.BFLOAT16}
  form:

- 1x  ValueError: g6_unsqueeze: dim 4 out of range [-4, 3] for rank 3
  form:

- 1x  ValueError: g6_unsqueeze: dim -5 out of range [-4, 3] for rank 3
  form:

Resolved by Refinement 5 (2026-12-03): every call is answered by g6_unsqueeze (row_split / elem_scatter paths; out-of-range dims raise RuntimeError 'Dimension out of range' like native). The native fallback is gone.
