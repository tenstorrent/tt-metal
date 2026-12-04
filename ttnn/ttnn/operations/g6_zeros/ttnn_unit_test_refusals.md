# g6_zeros: calls of ttnn.zeros in ttnn's own unit tests that g6_zeros refuses (run r19, native fallback off)

79 of 127 calls refused, 13 distinct reasons. Every one must be answered by g6_zeros itself, with ttnn.zeros's output (values, shape, padded shape, dtype, layout, memory config).

- 25x  TypeError: _g6_zeros_strict() takes 1 positional argument but 2 were given
  form: 

- 17x  UnsupportedAxisValue: g6_zeros: dtype=DataType.INT32 not in SUPPORTED [DataType.FLOAT32, DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 9x  UnsupportedAxisValue: g6_zeros: dtype=DataType.UINT32 not in SUPPORTED [DataType.FLOAT32, DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 7x  UnsupportedAxisValue: g6_zeros: dtype=DataType.UINT16 not in SUPPORTED [DataType.FLOAT32, DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 6x  ValueError: g6_zeros: shape must be 1 to 4 ints, got [1, 2, 3, 4, 5, 6, 7, 8, 9]
  form: 

- 4x  ValueError: g6_zeros: memory_config must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{
  form: 

- 2x  UnsupportedAxisValue: g6_zeros: dtype=DataType.BFLOAT4_B not in SUPPORTED [DataType.FLOAT32, DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 2x  ValueError: g6_zeros: shape must be 1 to 4 ints, got [1, 2, 3, 4, 5, 6, 7, 8]
  form: 

- 2x  ValueError: g6_zeros: shape must be 1 to 4 ints, got [1, 2, 3, 4, 5, 6, 7, 8, 1]
  form: 

- 2x  ValueError: g6_zeros: shape must be 1 to 4 ints, got Shape([1, 1, 8192, 3072])
  form: 

- 1x  ValueError: g6_zeros: shape must be 1 to 4 ints, got []
  form: 

- 1x  ValueError: g6_zeros: shape must be 1 to 4 ints, got [2, 1, 3, 40, 70]
  form: 

- 1x  ValueError: g6_zeros: memory_config must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_w
  form: 
