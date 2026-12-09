# gen_clone: calls of ttnn.clone in ttnn's own unit tests that gen_clone refuses (run r19, native fallback off)

42 of 258 calls refused, 9 distinct reasons. Every one must be answered by gen_clone itself, with ttnn.clone's output (values, shape, padded shape, dtype, layout, memory config).

- 8x  ValueError: gen_clone: input_tensor must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_wi
  form: 

- 7x  ValueError: gen_clone: input_tensor must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"
  form: 

- 6x  ValueError: gen_clone: input_tensor must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x
  form: 

- 4x  ValueError: gen_clone: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core
  form: 

- 4x  ValueError: gen_clone: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_a
  form: 

- 4x  ValueError: gen_clone: dtype DataType.FLOAT32 differs from the input's DataType.BFLOAT16: not supported (a clone keeps the dtype)
  form: 

- 4x  ValueError: gen_clone: input_tensor must be DRAM interleaved, got MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x
  form: 

- 3x  ValueError: gen_clone: dtype DataType.BFLOAT16 differs from the input's DataType.FLOAT32: not supported (a clone keeps the dtype)
  form: 

- 2x  ValueError: gen_clone: sub_core_grids not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form: 
