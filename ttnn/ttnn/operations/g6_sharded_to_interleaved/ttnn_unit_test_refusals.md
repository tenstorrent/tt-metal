# g6_sharded_to_interleaved: calls of ttnn.sharded_to_interleaved in ttnn's own unit tests that g6_sharded_to_interleaved refuses (run r19, native fallback off)

47 of 51 calls refused, 3 distinct reasons. Every one must be answered by g6_sharded_to_interleaved itself, with ttnn.sharded_to_interleaved's output (values, shape, padded shape, dtype, layout, memory config).

- 37x  ValueError: g6_sharded_to_interleaved: input_tensor must be TILE_LAYOUT, got Layout.ROW_MAJOR
  form:

- 8x  UnsupportedAxisValue: g6_sharded_to_interleaved: dtype=DataType.FLOAT32 not in SUPPORTED [DataType.BFLOAT16, DataType.BFLOAT8_B]
  form:

- 2x  ValueError: g6_sharded_to_interleaved: input_tensor must be HEIGHT_SHARDED or WIDTH_SHARDED, got TensorMemoryLayout.BLOCK_SHARDED
  form:

Resolved in Refinement 4 (2026-12-03): every form above is answered by g6_sharded_to_interleaved itself (no fallback); see test_g6_sharded_to_interleaved_ttnn_calls.py and the shim g6_s2i_shim.py (0 refusals).
