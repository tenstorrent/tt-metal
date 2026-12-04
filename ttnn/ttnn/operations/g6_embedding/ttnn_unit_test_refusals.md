# g6_embedding: calls of ttnn.embedding in ttnn's own unit tests that g6_embedding refuses (run r19, native fallback off)

319 of 391 calls refused, 13 distinct reasons. Every one must be answered by g6_embedding itself, with ttnn.embedding's output (values, shape, padded shape, dtype, layout, memory config).

- 112x  TypeError: _g6_embedding_strict() got an unexpected keyword argument 'queue_id'
  form: 

- 85x  UnsupportedAxisValue: g6_embedding: output_layout=Layout.ROW_MAJOR not in SUPPORTED [Layout.TILE]
  form: 

- 45x  UnsupportedAxisValue: g6_embedding: runtime_rows=True not in SUPPORTED [False]
  form: 

- 30x  ValueError: g6_embedding: embeddings_type EmbeddingsType.PADDED not supported (only GENERIC)
  form: 

- 17x  ValueError: g6_embedding: embeddings_type EmbeddingsType.BINARY not supported (only GENERIC)
  form: 

- 9x  ValueError: g6_embedding: D = 1 must be a multiple of 32
  form: 

- 6x  ValueError: g6_embedding: memory_config must be None or DRAM interleaved
  form: 

- 6x  ValueError: g6_embedding: output_tensor not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form: 

- 4x  ValueError: g6_embedding: weight must be ROW_MAJOR
  form: 

- 2x  ValueError: g6_embedding: no width block fits the per-core L1 bound of BB-05 (1347776 B) for D = 8224
  form: 

- 1x  ValueError: g6_embedding: D = 2 must be a multiple of 32
  form: 

- 1x  ValueError: g6_embedding: input_tensor dtype must be uint32, got DataType.BFLOAT16
  form: 

- 1x  ValueError: g6_embedding: padding_idx not supported (ttnn takes them; this op keeps the input's placement and dtype)
  form: 
