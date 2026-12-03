# g6_typecast: calls of ttnn.typecast in ttnn's own unit tests that g6_typecast refuses (run r19, native fallback off)

911 of 997 calls refused, 18 distinct reasons. Every one must be answered by g6_typecast itself, with ttnn.typecast's output (values, shape, padded shape, dtype, layout, memory config).

- 314x  TypeError: _g6_typecast_strict() got an unexpected keyword argument 'memory_config'
  form: 

- 248x  ValueError: g6_typecast: input must be interleaved
  form: 

- 73x  ValueError: g6_typecast: no conversion arm for DataType.FLOAT32 -> DataType.BFLOAT8_B
  form: 

- 72x  UnsupportedAxisValue: g6_typecast: output_dtype=DataType.BFLOAT4_B not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.BFLOAT8_B, DataType.INT32, DataType.UINT8, DataType.UINT32]
  form: 

- 55x  UnsupportedAxisValue: g6_typecast: dtype=DataType.INT8 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.UINT32, DataType.INT32, DataType.UINT16]
  form: 

- 54x  ValueError: g6_typecast: sub_core_grids must be None
  form: 

- 29x  UnsupportedAxisValue: g6_typecast: dtype=DataType.BFLOAT8_B not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.UINT32, DataType.INT32, DataType.UINT16]
  form: 

- 14x  TypeError: _g6_typecast_strict() takes 2 positional arguments but 3 were given
  form: 

- 12x  ValueError: g6_typecast: no conversion arm for DataType.INT32 -> DataType.FLOAT32
  form: 

- 10x  UnsupportedAxisValue: g6_typecast: output_dtype=DataType.INT8 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.BFLOAT8_B, DataType.INT32, DataType.UINT8, DataType.UINT32]
  form: 

- 9x  ValueError: g6_typecast: input must be on device
  form: 

- 8x  UnsupportedAxisValue: g6_typecast: dtype=DataType.UINT8 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.UINT32, DataType.INT32, DataType.UINT16]
  form: 

- 7x  ValueError: g6_typecast: rank must be 1..4, got 5
  form: 

- 2x  ValueError: g6_typecast: no conversion arm for DataType.UINT16 -> DataType.UINT32
  form: 

- 1x  TypeError: _g6_typecast_strict() got an unexpected keyword argument 'output_tensor'
  form: 

- 1x  UnsupportedAxisValue: g6_typecast: output_dtype=DataType.FP8_E4M3 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.BFLOAT8_B, DataType.INT32, DataType.UINT8, DataType.UINT32]
  form: 

- 1x  UnsupportedAxisValue: g6_typecast: dtype=DataType.FP8_E4M3 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.UINT32, DataType.INT32, DataType.UINT16]
  form: 

- 1x  ValueError: g6_typecast: no conversion arm for DataType.INT32 -> DataType.INT32
  form: 
