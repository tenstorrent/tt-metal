# g6_pad: calls of ttnn.pad in ttnn's own unit tests that g6_pad refuses (run r19, native fallback off)

677 of 855 calls refused, 42 distinct reasons.

**Resolved by Refinement 4 (2026-12-03):** with the native fallback removed, the shim (`tests/ttnn/unit_tests/operations/g6_pad/g6_pad_shim.py`) counts 0 refusals over the same tests. `test_g6_pad_ttnn_calls.py` replays every form below against ttnn.pad. Every one must be answered by g6_pad itself, with ttnn.pad's output (values, shape, padded shape, dtype, layout, memory config).

- 225x  TypeError: _g6_pad_strict() got multiple values for argument 'value'
  form:

- 81x  ValueError: g6_pad: rank must be 2..4, got 5
  form:

- 76x  UnsupportedAxisValue: g6_pad: dtype=DataType.BFLOAT8_B not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.INT32, DataType.UINT32]
  form:

- 72x  UnsupportedAxisValue: g6_pad: dtype=DataType.UINT16 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.INT32, DataType.UINT32]
  form:

- 58x  ValueError: g6_pad: sub_core_grids not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form:

- 21x  ValueError: g6_pad: sharded input_tensor is not supported
  form:

- 18x  ValueError: g6_pad: only low = 0 is supported, got (3, 25)
  form:

- 14x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_all
  form:

- 14x  ValueError: g6_pad: rank must be 2..4, got 6
  form:

- 13x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_a
  form:

- 12x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":7}], shape=[404, 256],
  form:

- 12x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::DRAM,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":0}], shape=[3225, 25
  form:

- 7x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[1, 1, 16, 64],"grid":[{"start":{"x":0,"
  form:

- 4x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":1,"y":0},"end":{"x":3,"y":7}, {"start":{"x":5,"y
  form:

- 4x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[1, 1, 16, 32],"grid":[{"start":{"x":0,"
  form:

- 4x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2, 3, 128, 128],"grid":[{"start":{"x":0
  form:

- 4x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2, 3, 64, 96],"grid":[{"start":{"x":0,"
  form:

- 4x  ValueError: g6_pad: rank must be 2..4, got 8
  form:

- 2x  ValueError: g6_pad: only low = 0 is supported, got (49290, 0)
  form:

- 2x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":6}], shape=[14, 256],
  form:

- 2x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[1, 1, 8, 64],"grid":[{"start":{"x":0,"y
  form:

- 2x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[1, 1, 8, 32],"grid":[{"start":{"x":0,"y
  form:

- 2x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2, 1, 16, 64],"grid":[{"start":{"x":0,"
  form:

- 2x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2, 3, 60, 40],"grid":[{"start":{"x":0,"
  form:

- 2x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[960, 192],
  form:

- 2x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[1920, 96],
  form:

- 2x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":2,"y":2}], shape=[64, 192],
  form:

- 2x  ValueError: g6_pad: rank must be 2..4, got 7
  form:

- 1x  ValueError: g6_pad: only low = 0 is supported, got (32, 32)
  form:

- 1x  ValueError: g6_pad: padding must hold 1..2 pairs, got 3
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[8, 64], or
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[16, 64], o
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[24, 64], o
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[32, 16], or
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[64, 16], or
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[96, 16], or
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[3840, 48],
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[16, 32], or
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[32, 32], or
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[48, 32], or
  form:

- 1x  ValueError: g6_pad: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[4, 4, 17, 24],"grid":[{"start":{"x":0,"
  form:

- 1x  ValueError: g6_pad: rank must be 2..4, got 1
  form:
