# ttnn call forms of ttnn's own unit tests that g6_ones refused (run of 2026-12-07, shim with the fallback off for the op; the shim ran ttnn.ones for each of them)

Count = number of refused calls. Sample = the first refused call form (shapes, dtypes, layouts, memory configs, arguments).

| Count | Refusal | Sample call form |
|---|---|---|
| 6 | TypeError: g6_ones() missing 1 required keyword-only argument: 'dtype' | ('ones', ((1, 32),), (('device', 'MeshDevice(1x1 grid, 1 devices)'), ('layout', 'Layout.TILE'))) |
| 3 | TypeError: g6_ones() takes 1 positional argument but 5 were given | ('ones', ((32, 32), 'DataType.BFLOAT16', 'Layout.TILE', 'MeshDevice(1x1 grid, 1 devices)', 'MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::L1,shard_spec=std::nullopt,nd_shard_spec=std::nullopt,created_with_nd_shard_spec=0,per_core_allocation=0,range_lockstep_alloc |
| 2 | TypeError: g6_ones() missing 2 required keyword-only arguments: 'dtype' and 'layout' | ('ones', ((32, 32),), (('device', 'MeshDevice(1x1 grid, 1 devices)'),)) |
