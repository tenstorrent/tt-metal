# g6_untilize: calls of ttnn.untilize in ttnn's own unit tests that g6_untilize refuses (run r19, native fallback off)

981 of 981 calls refused, 96 distinct reasons. Every one must be answered by g6_untilize itself, with ttnn.untilize's output (values, shape, padded shape, dtype, layout, memory config).

- 139x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_cor
  form: 

- 77x  ValueError: g6_untilize: use_multicore must be True, got False
  form: 

- 67x  ValueError: g6_untilize: input_tensor must have rank 4, got rank 3
  form: 

- 48x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2, 64, 64],"grid":[{"start":{"x":0
  form: 

- 37x  ValueError: g6_untilize: input_tensor must have rank 4, got rank 2
  form: 

- 27x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":0}, {"start":{"x"
  form: 

- 27x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":0}, {"start":{"x":
  form: 

- 25x  UnsupportedAxisValue: g6_untilize: dtype=DataType.BFLOAT8_B not in SUPPORTED [DataType.UINT32]
  form: 

- 24x  UnsupportedAxisValue: g6_untilize: dtype=DataType.BFLOAT16 not in SUPPORTED [DataType.UINT32]
  form: 

- 24x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[32, 128],"grid":[{"start":{"x":0,"
  form: 

- 24x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[96, 128],"grid":[{"start":{"x":0,"
  form: 

- 24x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[1, 96, 128],"grid":[{"start":{"x":
  form: 

- 24x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2, 96, 128],"grid":[{"start":{"x":
  form: 

- 24x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[64, 128],"grid":[{"start":{"x":0,"
  form: 

- 17x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_c
  form: 

- 16x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[256, 
  form: 

- 16x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[1024, 
  form: 

- 16x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[512, 2
  form: 

- 15x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[128, 
  form: 

- 12x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":3}], shape=[256, 1
  form: 

- 12x  ValueError: g6_untilize: input_tensor must be DRAM interleaved, got TensorMemoryLayout.ND_SHARDED in BufferType.L1
  form: 

- 11x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[512, 1
  form: 

- 11x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[256, 2
  form: 

- 11x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":3}], shape=[128, 1
  form: 

- 10x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":3}], shape=[64, 64
  form: 

- 10x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":0}], shape=[64, 1
  form: 

- 10x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2, 96, 96],"grid":[{"start":{"x":0
  form: 

- 10x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[5, 96, 96],"grid":[{"start":{"x":0
  form: 

- 10x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[3, 20, 40],"grid":[{"start":{"x":0
  form: 

- 10x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[5, 20, 40],"grid":[{"start":{"x":0
  form: 

- 9x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":0}], shape=[128, 
  form: 

- 9x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::DRAM,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":0}], shape=[128
  form: 

- 9x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":4}], shape=[160, 3
  form: 

- 9x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":4,"y":4}], shape=[32, 32
  form: 

- 9x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":4}], shape=[32, 1
  form: 

- 6x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[1, 25
  form: 

- 6x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[160, 6
  form: 

- 5x  ValueError: g6_untilize: input_tensor must be DRAM interleaved, got TensorMemoryLayout.HEIGHT_SHARDED in BufferType.L1
  form: 

- 4x  UnsupportedAxisValue: g6_untilize: dtype=DataType.FLOAT32 not in SUPPORTED [DataType.UINT32]
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[160, 4
  form: 

- 4x  ValueError: g6_untilize: input_tensor must be DRAM interleaved, got TensorMemoryLayout.WIDTH_SHARDED in BufferType.L1
  form: 

- 4x  ValueError: g6_untilize: input_tensor must be DRAM interleaved, got TensorMemoryLayout.BLOCK_SHARDED in BufferType.L1
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2, 32, 32],"grid":[{"start":{"x":0
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[32, 32],"grid":[{"start":{"x":0,"y
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[160, 40],"grid":[{"start":{"x":0,"
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[512, 3
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[256, 6
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":2}], shape=[192, 
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":0}], shape=[512, 9
  form: 

- 4x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":2,"y":2}], shape=[192, 9
  form: 

- 4x  ValueError: g6_untilize: input_tensor must be DRAM interleaved, got TensorMemoryLayout.ND_SHARDED in BufferType.DRAM
  form: 

- 3x  ValueError: g6_untilize: input_tensor must be DRAM interleaved, got TensorMemoryLayout.INTERLEAVED in BufferType.L1
  form: 

- 3x  ValueError: g6_untilize: sub_core_grids must be None, got {[0-0 - 7-0]}
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[8, 32]
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[4, 64]
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[1032,
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[8, 25
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[4128, 
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[32, 64
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[2064, 
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[16, 12
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":3}], shape=[1032, 
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":3}], shape=[8, 64]
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[16, 5
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[129, 
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[512, 1
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[4128, 
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[32, 8]
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":2,"y":2}], shape=[64, 64
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":2}], shape=[64, 1
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":2,"y":0}], shape=[160, 6
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":2,"y":3}], shape=[64, 64
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":2,"y":2}], shape=[64, 1
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[160, 6
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[3, 64, 64],"grid":[{"start":{"x":0
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[5, 64, 160],"grid":[{"start":{"x":
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[3, 160, 64],"grid":[{"start":{"x":
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[256, 256],"grid":[{"start":{"x":0,
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2064, 256],"grid":[{"start":{"x":0
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[128, 128],"grid":[{"start":{"x":0,
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[1032, 128],"grid":[{"start":{"x":0
  form: 

- 2x  UnsupportedAxisValue: g6_untilize: dtype=DataType.UINT8 not in SUPPORTED [DataType.UINT32]
  form: 

- 2x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[160, 
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":7}], shape=[4, 64]
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":7}], shape=[8, 32]
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[128, 6
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[1032, 
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[64, 12
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":3}], shape=[516, 1
  form: 

- 1x  ValueError: g6_untilize: input_tensor must be DRAM interleaved, got TensorMemoryLayout.HEIGHT_SHARDED in BufferType.DRAM
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[127, 
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[129, 
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[508, 3
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[516, 3
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[254, 6
  form: 

- 1x  ValueError: g6_untilize: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[258, 6
  form: 
