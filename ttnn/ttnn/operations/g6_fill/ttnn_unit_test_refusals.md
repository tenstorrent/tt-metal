# g6_fill: calls of ttnn.fill in ttnn's own unit tests that g6_fill refuses (run r19, native fallback off)

26 of 26 calls refused, 1 distinct reasons. Every one must be answered by g6_fill itself, with ttnn.fill's output (values, shape, padded shape, dtype, layout, memory config).

- 26x  TypeError: _g6_fill_strict() missing 1 required keyword-only argument: 'output_tensor'
  form: 
