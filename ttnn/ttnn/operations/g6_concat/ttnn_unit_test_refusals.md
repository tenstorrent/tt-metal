# g6_concat: calls of ttnn.concat in ttnn's own unit tests that g6_concat refuses (run r19, native fallback off)

576 of 607 calls refused, 14 distinct reasons. Every one must be answered by g6_concat itself, with ttnn.concat's output (values, shape, padded shape, dtype, layout, memory config).

- 231x  ValueError: g6_concat: rank must be 3 or 4, got 2
  form:

- 197x  ValueError: g6_concat: sharded inputs are refused; every input must be interleaved
  form:

- 58x  ValueError: g6_concat: sub_core_grids not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form:

- 34x  ValueError: g6_concat: rank must be 3 or 4, got 1
  form:

- 31x  ValueError: g6_concat: rank must be 3 or 4, got 5
  form:

- 13x  UnsupportedAxisValue: g6_concat: alignment='w_non_aligned' not in SUPPORTED ['tile_aligned', 'h_non_aligned']
  form:

- 2x  ValueError: g6_concat: groups 2 not supported (only 1)
  form:

- 2x  ValueError: g6_concat: groups 4 not supported (only 1)
  form:

- 2x  ExcludedCell: g6_concat: unsupported combination (refinement candidate): {'layout': Layout.ROW_MAJOR, 'concat_dim': 'w'}
  form:

- 2x  UnsupportedAxisValue: g6_concat: dtype=DataType.UINT8 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.BFLOAT8_B]
  form:

- 1x  ValueError: g6_concat: groups 0 not supported (only 1)
  form:

- 1x  UnsupportedAxisValue: g6_concat: dtype=DataType.INT32 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.BFLOAT8_B]
  form:

- 1x  UnsupportedAxisValue: g6_concat: dtype=DataType.UINT32 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.BFLOAT8_B]
  form:

- 1x  ValueError: g6_concat: zero-size inputs are not accepted: [[1, 1, 8, 64], [1, 1, 0, 64], [1, 1, 8, 64], [1, 1, 0, 64], [1, 1, 8, 64], [1, 1, 0, 64], [1, 1, 8, 64], [1, 1, 0, 64], [1, 1, 8, 64], [1, 1, 0, 64], [1,
  form:

## Status after Refinement 5 (2026-12-03)

Every call answered: the strict shim (`tests/plugins/g6_concat_shim.py`) over ttnn's 8 test files that call
ttnn.concat counts 752 calls, 0 refused, 0 failures. The replayed forms are in
`tests/ttnn/unit_tests/operations/g6_concat/test_g6_concat_ttnn_calls.py`.
