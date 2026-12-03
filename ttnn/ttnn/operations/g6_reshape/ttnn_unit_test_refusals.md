# g6_reshape: calls of ttnn.reshape in ttnn's own unit tests that g6_reshape refuses (run r19, native fallback off)

273 of 635 calls refused, 23 distinct reasons. Every one must be answered by g6_reshape itself, with ttnn.reshape's output (values, shape, padded shape, dtype, layout, memory config).

- 118x  TypeError: 
  form: 

- 82x  TypeError: _g6_reshape_strict() got an unexpected keyword argument 'sub_core_grids'
  form: 

- 12x  TypeError: _g6_reshape_strict() got an unexpected keyword argument 'reshape_tile_mode'
  form: 

- 8x  ValueError: g6_reshape: output rank must be 1..4, got 5
  form: 

- 6x  ValueError: g6_reshape: shape entries must be positive or a single -1, got [0, 1]
  form: 

- 6x  ValueError: g6_reshape: shape entries must be positive or a single -1, got [1, 0]
  form: 

- 6x  ValueError: g6_reshape: shape entries must be positive or a single -1, got [0, 0, 5]
  form: 

- 6x  ValueError: g6_reshape: shape entries must be positive or a single -1, got [0, 5, 0]
  form: 

- 3x  UnsupportedAxisValue: g6_reshape: dtype=DataType.UINT16 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.INT32, DataType.UINT32, DataType.BFLOAT8_B]
  form: 

- 3x  ValueError: g6_reshape: output rank must be 1..4, got 6
  form: 

- 3x  ValueError: g6_reshape: input rank must be 1..4, got 5
  form: 

- 3x  UnsupportedAxisValue: g6_reshape: input must be DRAM / L1 interleaved or L1 height / width / block sharded, got MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::DRAM,shard_spec=ShardSpec
  form: 

- 2x  ValueError: g6_reshape: shape [1, 64, 1024] holds 65536 elements, input holds 131072
  form: 

- 2x  ValueError: g6_reshape: shape [2, 64, 1024] holds 131072 elements, input holds 262144
  form: 

- 2x  ValueError: g6_reshape: shape [1, 1, 2048, 64] holds 131072 elements, input holds 262144
  form: 

- 2x  TypeError: _g6_reshape_strict() got an unexpected keyword argument 'pad_value'
  form: 

- 2x  ValueError: g6_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":0}], shape=[32, 102
  form: 

- 2x  ValueError: g6_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":0}], shape=[64, 128
  form: 

- 1x  ValueError: g6_reshape: shape [1, 256] holds 256 elements, input holds 8192
  form: 

- 1x  ValueError: g6_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[128, 32
  form: 

- 1x  ValueError: g6_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":0}], shape=[64, 128
  form: 

- 1x  ValueError: g6_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":7}], shape=[128, 12
  form: 

- 1x  ExcludedCell: g6_reshape: unsupported (refinement candidate): a sharded input whose reshape is not a view and whose native output shard placement is not derived (ROW_MAJOR, COL_MAJOR orientation, multi-range block 
  form: 
