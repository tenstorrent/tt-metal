# gen_interleaved_to_sharded: calls of ttnn.interleaved_to_sharded in ttnn's own unit tests that gen_interleaved_to_sharded refuses (run r19, native fallback off)

447 of 447 calls refused, 15 distinct reasons. Every one must be answered by gen_interleaved_to_sharded itself, with ttnn.interleaved_to_sharded's output (values, shape, padded shape, dtype, layout, memory config).

- 85x  ValueError: gen_interleaved_to_sharded: memory_config must name L1, got BufferType.DRAM
  form: 

- 64x  ValueError: gen_interleaved_to_sharded: input_tensor must be in TILE_LAYOUT, got Layout.ROW_MAJOR
  form: 

- 64x  ValueError: gen_interleaved_to_sharded: input_tensor must be in DRAM, got BufferType.L1
  form: 

- 44x  ValueError: gen_interleaved_to_sharded: output_dtype DataType.FLOAT32 differs from the input's: not supported
  form: 

- 44x  ValueError: gen_interleaved_to_sharded: output_dtype DataType.BFLOAT8_B differs from the input's: not supported
  form: 

- 40x  ValueError: gen_interleaved_to_sharded: output_dtype DataType.BFLOAT16 differs from the input's: not supported
  form: 

- 34x  ValueError: gen_interleaved_to_sharded: dtype must be bfloat16, got DataType.BFLOAT8_B
  form: 

- 26x  ValueError: gen_interleaved_to_sharded: dtype must be bfloat16, got DataType.FLOAT32
  form: 

- 20x  ValueError: gen_interleaved_to_sharded: memory_config must be HEIGHT_SHARDED or WIDTH_SHARDED, got TensorMemoryLayout.BLOCK_SHARDED
  form: 

- 17x  UnsupportedAxisValue: gen_interleaved_to_sharded: alignment='tile_aligned' not in SUPPORTED ['h_non_aligned']
  form: 

- 4x  ValueError: gen_interleaved_to_sharded: memory_config must be HEIGHT_SHARDED or WIDTH_SHARDED, got TensorMemoryLayout.ND_SHARDED
  form: 

- 2x  ValueError: gen_interleaved_to_sharded: rank must be 2 or 4, got 3
  form: 

- 1x  ValueError: gen_interleaved_to_sharded: shard shape [0, 64] is not a positive multiple of the 32x32 tile
  form: 

- 1x  ValueError: gen_interleaved_to_sharded: preallocated_output not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form: 

- 1x  ValueError: gen_interleaved_to_sharded: height shard of 1 tile columns does not match the tensor's 0 tile columns
  form: 
