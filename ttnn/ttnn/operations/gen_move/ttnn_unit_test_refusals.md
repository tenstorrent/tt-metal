# ttnn call forms of ttnn's own unit tests that gen_move refused (run of 2026-12-07, shim with the fallback off for the op; the shim ran ttnn.move for each of them)

Count = number of refused calls. Sample = the first refused call form (shapes, dtypes, layouts, memory configs, arguments).

| Count | Refusal | Sample call form |
|---|---|---|
| 6 | ValueError: gen_move: input must be in L1, got BufferType.DRAM | ('move', (('T', (1, 12, 40, 256), 'DataType.BFLOAT16', 'Layout.TILE', 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_allocation=0,range_lockstep_allocation=0)'),), ()) |
