# ttnn call forms of ttnn's own unit tests that g6_tilize_with_zero_padding refused (run of 2026-12-07, shim with the fallback off for the op; the shim ran ttnn.tilize_with_zero_padding for each of them)

Count = number of refused calls. Sample = the first refused call form (shapes, dtypes, layouts, memory configs, arguments).

| Count | Refusal | Sample call form |
|---|---|---|
| 123 | TypeError: g6_tilize_with_zero_padding() got an unexpected keyword argument 'use_multicore' | ('tilize_with_zero_padding', (('T', (1, 1, 1, 50304), 'DataType.BFLOAT16', 'Layout.ROW_MAJOR', 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_allocation=0,range_lockstep |
| 9 | ValueError: g6_tilize_with_zero_padding: input must have rank 4, got rank 2 | ('tilize_with_zero_padding', (('T', (10, 10), 'DataType.FLOAT32', 'Layout.ROW_MAJOR', 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_allocation=0,range_lockstep_allocati |
| 6 | ValueError: g6_tilize_with_zero_padding: input must have rank 4, got rank 1 | ('tilize_with_zero_padding', (('T', (30,), 'DataType.FLOAT32', 'Layout.ROW_MAJOR', 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_allocation=0,range_lockstep_allocation= |
| 3 | TypeError: g6_tilize_with_zero_padding() got an unexpected keyword argument 'memory_config' | ('tilize_with_zero_padding', (('T', (1, 1, 30, 32), 'DataType.BFLOAT16', 'Layout.ROW_MAJOR', 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_allocation=0,range_lockstep_a |
