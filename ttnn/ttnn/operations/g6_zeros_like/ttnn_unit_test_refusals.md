# g6_zeros_like: calls of ttnn.zeros_like in ttnn's own unit tests that g6_zeros_like refuses (run r19, native fallback off)

65 of 104 calls refused, 21 distinct reasons. Every one must be answered by g6_zeros_like itself, with ttnn.zeros_like's output (values, shape, padded shape, dtype, layout, memory config).

- 15x  ValueError: g6_zeros_like: dtype DataType.UINT16 differs from the input's DataType.BFLOAT16: not supported
  form: 

- 7x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (1,)
  form: 

- 6x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (5, 5, 5, 5, 1, 1, 1)
  form: 

- 6x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (1, 1, 20, 16)
  form: 

- 4x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (2, 3)
  form: 

- 3x  ValueError: g6_zeros_like: input_tensor must have rank >= 1, got shape ()
  form: 

- 2x  ValueError: g6_zeros_like: dtype DataType.BFLOAT16 differs from the input's DataType.UINT32: not supported
  form: 

- 2x  ValueError: g6_zeros_like: dtype DataType.FLOAT32 differs from the input's DataType.UINT32: not supported
  form: 

- 2x  ValueError: g6_zeros_like: dtype DataType.FLOAT32 differs from the input's DataType.BFLOAT16: not supported
  form: 

- 2x  ValueError: g6_zeros_like: dtype DataType.BFLOAT16 differs from the input's DataType.FLOAT32: not supported
  form: 

- 2x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (33, 35, 37)
  form: 

- 2x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (7, 13, 129, 33)
  form: 

- 2x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (2, 3, 5, 33, 128)
  form: 

- 2x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (5, 2, 3, 5, 33, 128)
  form: 

- 2x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (1, 4736)
  form: 

- 1x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (1, 2048, 1, 64)
  form: 

- 1x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (1, 55, 43)
  form: 

- 1x  ValueError: g6_zeros_like: last two dims of a TILE input_tensor must be multiples of 32, got (11, 29, 14, 1)
  form: 

- 1x  ValueError: g6_zeros_like: dtype DataType.UINT32 differs from the input's DataType.BFLOAT16: not supported
  form: 

- 1x  UnsupportedAxisValue: g6_zeros_like: dtype=DataType.UINT16 not in SUPPORTED [DataType.FLOAT32, DataType.BFLOAT8_B, DataType.BFLOAT16]
  form: 

- 1x  ValueError: g6_zeros_like: dtype DataType.UINT32 differs from the input's DataType.UINT16: not supported
  form: 
