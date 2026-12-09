# gen_reshard: calls of ttnn.reshard in ttnn's own unit tests that gen_reshard refuses (run r19, native fallback off)

2 of 2 calls refused, 1 distinct reasons. Every one must be answered by gen_reshard itself, with ttnn.reshard's output (values, shape, padded shape, dtype, layout, memory config).

- 2x  UnsupportedAxisValue: gen_reshard: dtype=DataType.BFLOAT16 not in SUPPORTED [DataType.BFLOAT8_B]
  form: 
