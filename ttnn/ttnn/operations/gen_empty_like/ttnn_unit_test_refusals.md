# ttnn call forms of ttnn's own unit tests that gen_empty_like refused (run of 2026-12-07, shim with the fallback off for the op; the shim ran ttnn.empty_like for each of them)

Count = number of refused calls. Sample = the first refused call form (shapes, dtypes, layouts, memory configs, arguments).

| Count | Refusal | Sample call form |
|---|---|---|
| 4 | TypeError: gen_empty_like() got an unexpected keyword argument 'layout' | ('empty_like', (('T', (2, 1, 4, 4), 'DataType.BFLOAT16', 'Layout.TILE', 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_allocation=0,range_lockstep_allocation=0)'),), ((' |
