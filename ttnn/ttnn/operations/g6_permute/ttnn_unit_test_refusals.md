# g6_permute: calls of ttnn.permute in ttnn's own unit tests that g6_permute refuses (run r19, native fallback off)

1597 of 1604 calls refused, 35 distinct reasons. Every one must be answered by g6_permute itself, with ttnn.permute's output (values, shape, padded shape, dtype, layout, memory config).

- 553x  UnsupportedAxisValue: g6_permute: dtype=DataType.INT32 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 412x  UnsupportedAxisValue: g6_permute: rank=5 not in SUPPORTED [4, 6]
  form: 

- 408x  UnsupportedAxisValue: g6_permute: dtype=DataType.FLOAT32 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 68x  UnsupportedAxisValue: g6_permute: dtype=DataType.UINT32 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form: 

- 19x  UnsupportedAxisValue: g6_permute: rank=3 not in SUPPORTED [4, 6]
  form: 

- 17x  UnsupportedAxisValue: g6_permute: dims=(0, 1, 3, 2) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 13x  UnsupportedAxisValue: g6_permute: dims=(1, 0, 2, 3) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 7x  UnsupportedAxisValue: g6_permute: dims=(0, 1, 2, 3) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 6x  UnsupportedAxisValue: g6_permute: dims=(1, 0, 3, 2) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 6x  UnsupportedAxisValue: g6_permute: dims=(1, 2, 0, 3) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 6x  UnsupportedAxisValue: g6_permute: dims=(2, 0, 1, 3) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 6x  UnsupportedAxisValue: g6_permute: dims=(2, 1, 0, 3) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 5x  UnsupportedAxisValue: g6_permute: dims=(2, 3, 0, 1) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 5x  UnsupportedAxisValue: g6_permute: dims=(0, 2, 3, 1) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 5x  UnsupportedAxisValue: g6_permute: dims=(3, 2, 1, 0) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(0, 3, 2, 1) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(3, 1, 2, 0) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(1, 3, 2, 0) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(3, 0, 2, 1) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(2, 3, 1, 0) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(3, 2, 0, 1) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  ExcludedCell: g6_permute: unsupported combination (refinement candidate): {'dtype': DataType.BFLOAT16, 'layout': Layout.TILE, 'dims': (0, 3, 1, 2)}
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(1, 2, 3, 0) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(2, 1, 3, 0) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  UnsupportedAxisValue: g6_permute: dims=(2, 0, 3, 1) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 4x  ValueError: g6_permute: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":7}], shape=[12544,
  form: 

- 4x  ValueError: g6_permute: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::HEIGHT_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":7}], shape=[6272, 
  form: 

- 2x  ValueError: g6_permute: dims (0, 1, 2) has 3 entries, the tensor has rank 4
  form: 

- 2x  UnsupportedAxisValue: g6_permute: rank=2 not in SUPPORTED [4, 6]
  form: 

- 2x  UnsupportedAxisValue: g6_permute: rank=8 not in SUPPORTED [4, 6]
  form: 

- 2x  ValueError: g6_permute: pad_value 35.0 not supported (only 0.0)
  form: 

- 2x  ValueError: g6_permute: pad_value -inf not supported (only 0.0)
  form: 

- 1x  UnsupportedAxisValue: g6_permute: dims=(0, 2, 4, 3, 5, 1) not in SUPPORTED [(0, 2, 1, 3), (0, 1, 4, 2, 5, 3), (0, 3, 1, 2)]
  form: 

- 1x  UnsupportedAxisValue: g6_permute: buffer='l1_height_sharded' not in SUPPORTED ['dram', 'l1']
  form: 

- 1x  ExcludedCell: g6_permute: unsupported combination (refinement candidate): {'layout': Layout.ROW_MAJOR, 'dims': (0, 2, 1, 3)}
  form: 
