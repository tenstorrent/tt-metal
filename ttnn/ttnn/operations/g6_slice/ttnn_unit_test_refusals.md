# g6_slice: calls of ttnn.slice in ttnn's own unit tests that g6_slice refuses (run r19, native fallback off)

936 of 5604 calls refused, 54 distinct reasons. Every one must be answered by g6_slice itself, with ttnn.slice's output (values, shape, padded shape, dtype, layout, memory config).

- 217x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":0}], shape=[8, 16],
  form:

- 217x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":6}], shape=[8, 16],
  form:

- 104x  UnsupportedAxisValue: g6_slice: step_mode='strided' not in SUPPORTED ['unit_step']
  form:

- 71x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_a
  form:

- 45x  UnsupportedAxisValue: g6_slice: dtype=DataType.UINT16 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.INT32, DataType.UINT32, DataType.BFLOAT8_B, DataType.BFLOAT4_B]
  form:

- 36x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core
  form:

- 24x  ValueError: g6_slice: rank must be 2 to 4, got 5
  form:

- 23x  ValueError: g6_slice: rank must be 2 to 4, got 1
  form:

- 20x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[8, 16],
  form:

- 16x  ValueError: g6_slice: sub_core_grids not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form:

- 16x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":0}], shape=[32, 16],
  form:

- 16x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[32, 16],
  form:

- 10x  UnsupportedAxisValue: g6_slice: dtype=DataType.UINT8 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.INT32, DataType.UINT32, DataType.BFLOAT8_B, DataType.BFLOAT4_B]
  form:

- 9x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":6}], shape=[3779, 16
  form:

- 9x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[128],"grid":[{"start":{"x":0,"y":0},"
  form:

- 9x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[64],"grid":[{"start":{"x":0,"y":0},"e
  form:

- 8x  ValueError: g6_slice: empty selection, output shape (0, 1, 55, 95)
  form:

- 8x  ValueError: g6_slice: empty selection, output shape (0, 1, 55, 5)
  form:

- 7x  UnsupportedAxisValue: g6_slice: memory_config='TensorMemoryLayout.ND_SHARDED' not in SUPPORTED ['dram_interleaved', 'l1_interleaved', 'l1_width_sharded']
  form:

- 5x  ValueError: g6_slice: output_tensor not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form:

- 5x  UnsupportedAxisValue: g6_slice: memory_config='TensorMemoryLayout.HEIGHT_SHARDED' not in SUPPORTED ['dram_interleaved', 'l1_interleaved', 'l1_width_sharded']
  form:

- 4x  ValueError: g6_slice: empty selection, output shape (0, 256)
  form:

- 4x  ValueError: g6_slice: empty selection, output shape (0, 512)
  form:

- 4x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[128, 128]
  form:

- 3x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[2048],"grid":[{"start":{"x":0,"y":0},
  form:

- 3x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[1024],"grid":[{"start":{"x":0,"y":0},
  form:

- 2x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}, {"start":{"x":3,
  form:

- 2x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}, {"start":{"x":2,
  form:

- 2x  ValueError: g6_slice: empty selection, output shape (0, 32, 32, 32)
  form:

- 2x  ValueError: g6_slice: empty selection, output shape (32, 0, 32, 32)
  form:

- 2x  ValueError: g6_slice: empty selection, output shape (32, 32, 0, 32)
  form:

- 2x  ValueError: g6_slice: rank must be 2 to 4, got 7
  form:

- 2x  ValueError: g6_slice: tensor begins need both slice_dim and num_devices
  form:

- 2x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::ND_SHARDED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec={"shard_shape":[36],"grid":[{"start":{"x":0,"y":0},"e
  form:

- 2x  ValueError: g6_slice: starts tensor must be uint32 of shape (4,), got DataType.INT32 (4,)
  form:

- 2x  ValueError: g6_slice: every step must be >= 1, got [1, 1, 1, -1]
  form:

- 2x  ValueError: g6_slice: every step must be >= 1, got [1, 1, 1, -2]
  form:

- 2x  ValueError: g6_slice: every step must be >= 1, got [1, 1, 1, 0]
  form:

- 2x  ValueError: g6_slice: every step must be >= 1, got [1, 1, -2, 1]
  form:

- 2x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":7}], shape=[128, 256]
  form:

- 2x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":7}], shape=[128, 256]
  form:

- 1x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":2,"y":0},"end":{"x":5,"y":6}], shape=[7558, 16
  form:

- 1x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":1,"y":0},"end":{"x":3,"y":6}, {"start":{"x":5,
  form:

- 1x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":4,"y":0},"end":{"x":7,"y":0}], shape=[3307, 16
  form:

- 1x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":0}], shape=[3307, 16
  form:

- 1x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":0}], shape=[1654, 16
  form:

- 1x  ValueError: g6_slice: empty selection, output shape (32, 32, 32, 0)
  form:

- 1x  ValueError: g6_slice: empty selection, output shape (0, 7)
  form:

- 1x  ValueError: g6_slice: empty selection, output shape (1, 8, 0, 2)
  form:

- 1x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":1,"y":1}], shape=[32, 64],
  form:

- 1x  ValueError: g6_slice: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":3,"y":0}], shape=[1, 20],
  form:

- 1x  ValueError: g6_slice: empty selection, output shape (1, 1, 0, 64)
  form:

- 1x  ValueError: g6_slice: num_devices 0 does not divide N_2 = 64
  form:

- 1x  ValueError: g6_slice: every step must be >= 1, got [1, 1, 0, 1]
  form:


## Resolved (Refinement 7, 2026-12-03)

Every call above is answered by g6_slice itself; the native fallback is gone. With the shim
(`tests/ttnn/unit_tests/operations/g6_slice/g6_slice_shim.py`) over test_slice.py, test_getitem.py, test_fold_op.py,
test_zero_divisor_guards.py and the fused parallel/sequential tests: 10,624 calls, 0 refusals, 36 calls both ops reject,
1015 passed / 298 skipped. Replay of the call forms against ttnn.slice: `test_g6_slice_ttnn_calls.py`.
