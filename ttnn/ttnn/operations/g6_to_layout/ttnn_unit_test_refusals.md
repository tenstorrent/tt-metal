# g6_to_layout: calls of ttnn.to_layout in ttnn's own unit tests that g6_to_layout refuses (run r19, native fallback off)

940 of 2688 calls refused, 24 distinct reasons. Every one must be answered by g6_to_layout itself, with ttnn.to_layout's output (values, shape, padded shape, dtype, layout, memory config).

- 246x  ValueError: g6_to_layout: sub_core_grids not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form: 

- 227x  ValueError: g6_to_layout: input rank 1 is outside 2 to 4
  form: 

- 125x  ExcludedCell: g6_to_layout: unsupported combination (refinement candidate): {'dtype': DataType.BFLOAT16, 'memory_layout': TensorMemoryLayout.HEIGHT_SHARDED}
  form: 

- 104x  UnsupportedAxisValue: g6_to_layout: memory_layout=TensorMemoryLayout.ND_SHARDED not in SUPPORTED [TensorMemoryLayout.INTERLEAVED, TensorMemoryLayout.HEIGHT_SHARDED, TensorMemoryLayout.BLOCK_SHARDED]
  form: 

- 54x  ValueError: g6_to_layout: memory_config names a sharded placement; the output is interleaved
  form: 

- 40x  UnsupportedAxisValue: g6_to_layout: dtype=DataType.FLOAT32 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 28x  UnsupportedAxisValue: g6_to_layout: memory_layout=TensorMemoryLayout.WIDTH_SHARDED not in SUPPORTED [TensorMemoryLayout.INTERLEAVED, TensorMemoryLayout.HEIGHT_SHARDED, TensorMemoryLayout.BLOCK_SHARDED]
  form: 

- 21x  ValueError: g6_to_layout: input rank 5 is outside 2 to 4
  form: 

- 12x  ValueError: g6_to_layout: pad_value -2 not supported (only 0.0)
  form: 

- 12x  UnsupportedAxisValue: g6_to_layout: dtype=DataType.FP8_E4M3 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 9x  UnsupportedAxisValue: g6_to_layout: dtype=DataType.INT32 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 9x  UnsupportedAxisValue: g6_to_layout: dtype=DataType.UINT16 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 9x  UnsupportedAxisValue: g6_to_layout: dtype=DataType.INT8 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 8x  ValueError: g6_to_layout: pad_value 1.5 not supported (only 0.0)
  form: 

- 6x  ValueError: g6_to_layout: pad_value 5 not supported (only 0.0)
  form: 

- 6x  ValueError: g6_to_layout: pad_value 1 not supported (only 0.0)
  form: 

- 4x  ValueError: g6_to_layout: input rank 6 is outside 2 to 4
  form: 

- 4x  ExcludedCell: g6_to_layout: unsupported combination (refinement candidate): {'dtype': DataType.BFLOAT16, 'memory_layout': TensorMemoryLayout.BLOCK_SHARDED}
  form: 

- 3x  ValueError: g6_to_layout: input rank 0 is outside 2 to 4
  form: 

- 3x  UnsupportedAxisValue: g6_to_layout: dtype=DataType.UINT32 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 3x  ValueError: g6_to_layout: pad_value -128 not supported (only 0.0)
  form: 

- 3x  ValueError: g6_to_layout: pad_value 127 not supported (only 0.0)
  form: 

- 2x  ValueError: g6_to_layout: a sharded input needs an interleaved memory_config for the output
  form: 

- 2x  UnsupportedAxisValue: g6_to_layout: dtype=DataType.UINT8 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 
