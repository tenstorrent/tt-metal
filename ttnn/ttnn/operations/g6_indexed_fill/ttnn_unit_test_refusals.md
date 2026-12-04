# g6_indexed_fill: calls of ttnn.indexed_fill in ttnn's own unit tests that g6_indexed_fill refuses (run r19, native fallback off)

65 of 65 calls refused, 19 distinct reasons. Every one must be answered by g6_indexed_fill itself, with ttnn.indexed_fill's output (values, shape, padded shape, dtype, layout, memory config).

- 16x  ValueError: g6_indexed_fill: batch_ids must have rank 1, got shape [1, 1, 1, 3]
  form: 

- 14x  ValueError: g6_indexed_fill: batch_ids must have rank 1, got shape [1, 1, 1, 2]
  form: 

- 8x  ValueError: g6_indexed_fill: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per
  form: 

- 4x  ValueError: g6_indexed_fill: batch_ids must have rank 1, got shape [1, 1, 1, 1]
  form: 

- 3x  ValueError: g6_indexed_fill: dim must be 0, got 3
  form: 

- 2x  ValueError: g6_indexed_fill: batch_ids must have rank 1, got shape [1, 1, 1, 14]
  form: 

- 2x  ValueError: g6_indexed_fill: batch_ids must have rank 1, got shape [1, 1, 1, 4]
  form: 

- 2x  ValueError: g6_indexed_fill: dim must be 0, got 1
  form: 

- 2x  ValueError: g6_indexed_fill: dim must be 0, got 2
  form: 

- 2x  ValueError: g6_indexed_fill: dim must be 0, got -1
  form: 

- 2x  ValueError: g6_indexed_fill: dim must be 0, got -2
  form: 

- 1x  ValueError: g6_indexed_fill: batch_ids must have rank 1, got shape [1, 1, 1, 6]
  form: 

- 1x  ValueError: g6_indexed_fill: batch_ids must have rank 1, got shape [1, 1, 1, 17]
  form: 

- 1x  ValueError: g6_indexed_fill: batch_ids must have rank 1, got shape [1, 1, 1, 18]
  form: 

- 1x  ValueError: g6_indexed_fill: dim must be 0, got 4
  form: 

- 1x  ValueError: g6_indexed_fill: dim must be 0, got -5
  form: 

- 1x  ValueError: g6_indexed_fill: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,
  form: 

- 1x  ValueError: g6_indexed_fill: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,p
  form: 

- 1x  ValueError: g6_indexed_fill: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,p
  form: 
