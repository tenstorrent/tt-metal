# gen_to_memory_config: calls of ttnn.to_memory_config in ttnn's own unit tests that gen_to_memory_config refuses (run r19, native fallback off)

2377 of 3426 calls refused, 18 distinct reasons. Every one must be answered by gen_to_memory_config itself, with ttnn.to_memory_config's output (values, shape, padded shape, dtype, layout, memory config).

- 1294x  UnsupportedAxisValue: gen_to_memory_config: layout=Layout.ROW_MAJOR not in SUPPORTED [Layout.TILE]
  form: 

- 336x  ValueError: gen_to_memory_config: memory_config shard orientation ShardOrientation.COL_MAJOR is not ROW_MAJOR
  form: 

- 234x  UnsupportedAxisValue: gen_to_memory_config: dtype=DataType.FLOAT32 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B, DataType.BFLOAT4_B, DataType.UINT32, DataType.INT32]
  form: 

- 168x  ValueError: gen_to_memory_config: input shard orientation ShardOrientation.COL_MAJOR is not ROW_MAJOR
  form: 

- 66x  UnsupportedAxisValue: gen_to_memory_config: out_scheme='TensorMemoryLayout.ND_SHARDED' not in SUPPORTED ['interleaved', 'height_sharded', 'width_sharded', 'block_sharded']
  form: 

- 40x  UnsupportedAxisValue: gen_to_memory_config: dtype=DataType.UINT16 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B, DataType.BFLOAT4_B, DataType.UINT32, DataType.INT32]
  form: 

- 37x  ValueError: gen_to_memory_config: output_tensor not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form: 

- 34x  ValueError: gen_to_memory_config: dtype DataType.FLOAT32 differs from the input's DataType.BFLOAT16: not supported
  form: 

- 34x  ValueError: gen_to_memory_config: dtype DataType.BFLOAT16 differs from the input's DataType.FLOAT32: not supported
  form: 

- 34x  ValueError: gen_to_memory_config: dtype DataType.BFLOAT8_B differs from the input's DataType.BFLOAT16: not supported
  form: 

- 34x  ValueError: gen_to_memory_config: dtype DataType.BFLOAT16 differs from the input's DataType.BFLOAT8_B: not supported
  form: 

- 26x  UnsupportedAxisValue: gen_to_memory_config: in_scheme='TensorMemoryLayout.ND_SHARDED' not in SUPPORTED ['interleaved', 'height_sharded', 'width_sharded', 'block_sharded']
  form: 

- 16x  UnsupportedAxisValue: gen_to_memory_config: rank=5 not in SUPPORTED [2, 3, 4]
  form: 

- 11x  UnsupportedAxisValue: gen_to_memory_config: dtype=DataType.UINT8 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B, DataType.BFLOAT4_B, DataType.UINT32, DataType.INT32]
  form: 

- 4x  UnsupportedAxisValue: gen_to_memory_config: rank=6 not in SUPPORTED [2, 3, 4]
  form: 

- 4x  UnsupportedAxisValue: gen_to_memory_config: rank=7 not in SUPPORTED [2, 3, 4]
  form: 

- 4x  UnsupportedAxisValue: gen_to_memory_config: rank=8 not in SUPPORTED [2, 3, 4]
  form: 

- 1x  UnsupportedAxisValue: gen_to_memory_config: dtype=DataType.FP8_E4M3 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B, DataType.BFLOAT4_B, DataType.UINT32, DataType.INT32]
  form: 
