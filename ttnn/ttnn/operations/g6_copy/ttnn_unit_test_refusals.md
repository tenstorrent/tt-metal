# g6_copy: calls of ttnn.copy in ttnn's own unit tests that g6_copy refuses (run r19, native fallback off)

27 of 38 calls refused, 8 distinct reasons. Every one must be answered by g6_copy itself, with ttnn.copy's output (values, shape, padded shape, dtype, layout, memory config).

- 5x  UnsupportedAxisValue: g6_copy: dtype=DataType.UINT16 not in SUPPORTED [DataType.FLOAT32, DataType.BFLOAT16, DataType.BFLOAT8_B, DataType.INT32, DataType.UINT32]
  form: 

- 4x  ExcludedCell: g6_copy: unsupported combination (refinement candidate): {'dtype': DataType.UINT32, 'layout': Layout.TILE}
  form: 

- 4x  ExcludedCell: g6_copy: unsupported combination (refinement candidate): {'dtype': DataType.INT32, 'layout': Layout.TILE}
  form: 

- 4x  ValueError: g6_copy: tensors must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y
  form: 

- 4x  ValueError: g6_copy: tensors must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y
  form: 

- 4x  ValueError: g6_copy: tensors must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"
  form: 

- 1x  ValueError: g6_copy: memory configs differ: input MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":0}], s
  form: 

- 1x  ValueError: g6_copy: tensors must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y
  form: 
