# ttnn call forms of ttnn's own unit tests that gen_empty refused (run of 2026-12-07, shim with the fallback off for the op; the shim ran ttnn.empty for each of them)

Count = number of refused calls. Sample = the first refused call form (shapes, dtypes, layouts, memory configs, arguments).

| Count | Refusal | Sample call form |
|---|---|---|
| 28 | TypeError: gen_empty() takes 1 positional argument but 4 were given | ('empty', ((1, 1, 32, 32), 'DataType.BFLOAT16', 'Layout.TILE', 'MeshDevice(1x1 grid, 1 devices)'), ()) |
| 12 | TypeError: gen_empty() takes 1 positional argument but 5 were given | ('empty', ((1, 1, 32, 32), 'DataType.BFLOAT16', 'Layout.TILE', 'MeshDevice(1x1 grid, 1 devices)', 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_allocation=0,range_locks |
| 9 | TypeError: gen_empty() missing 1 required keyword-only argument: 'memory_config' | ('empty', ('Shape([1, 256])',), (('device', 'MeshDevice(1x1 grid, 1 devices)'), ('dtype', 'DataType.BFLOAT16'), ('layout', 'Layout.ROW_MAJOR'))) |
| 1 | TypeError: gen_empty() missing 3 required keyword-only arguments: 'dtype', 'layout', and 'memory_config' | ('empty', ((2, 1, 16, 32),), (('device', 'MeshDevice(1x1 grid, 1 devices)'),)) |
