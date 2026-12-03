# g6_expand: calls of ttnn.expand in ttnn's own unit tests that g6_expand refuses (run r19, native fallback off)

87 of 87 calls refused, 2 distinct reasons. Every one must be answered by g6_expand itself, with ttnn.expand's output (values, shape, padded shape, dtype, layout, memory config).

- 45x  UnsupportedAxisValue: g6_expand: dtype=DataType.FLOAT32 not in SUPPORTED [DataType.BFLOAT16]
  form: 

- 42x  UnsupportedAxisValue: g6_expand: dtype=DataType.INT32 not in SUPPORTED [DataType.BFLOAT16]
  form: 
