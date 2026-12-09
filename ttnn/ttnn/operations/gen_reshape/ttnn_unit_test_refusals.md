# gen_reshape: calls of ttnn.reshape in ttnn's own unit tests that gen_reshape refuses (run r19, native fallback off)

273 of 635 calls refused, 23 distinct reasons. Every one must be answered by gen_reshape itself, with ttnn.reshape's output (values, shape, padded shape, dtype, layout, memory config).

- 118x  TypeError:
  form:

- 82x  TypeError: _gen_reshape_strict() got an unexpected keyword argument 'sub_core_grids'
  form:

- 12x  TypeError: _gen_reshape_strict() got an unexpected keyword argument 'reshape_tile_mode'
  form:

- 8x  ValueError: gen_reshape: output rank must be 1..4, got 5
  form:

- 6x  ValueError: gen_reshape: shape entries must be positive or a single -1, got [0, 1]
  form:

- 6x  ValueError: gen_reshape: shape entries must be positive or a single -1, got [1, 0]
  form:

- 6x  ValueError: gen_reshape: shape entries must be positive or a single -1, got [0, 0, 5]
  form:

- 6x  ValueError: gen_reshape: shape entries must be positive or a single -1, got [0, 5, 0]
  form:

- 3x  UnsupportedAxisValue: gen_reshape: dtype=DataType.UINT16 not in SUPPORTED [DataType.BFLOAT16, DataType.FLOAT32, DataType.INT32, DataType.UINT32, DataType.BFLOAT8_B]
  form:

- 3x  ValueError: gen_reshape: output rank must be 1..4, got 6
  form:

- 3x  ValueError: gen_reshape: input rank must be 1..4, got 5
  form:

- 3x  UnsupportedAxisValue: gen_reshape: input must be DRAM / L1 interleaved or L1 height / width / block sharded, got MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::DRAM,shard_spec=ShardSpec
  form:

- 2x  ValueError: gen_reshape: shape [1, 64, 1024] holds 65536 elements, input holds 131072
  form:

- 2x  ValueError: gen_reshape: shape [2, 64, 1024] holds 131072 elements, input holds 262144
  form:

- 2x  ValueError: gen_reshape: shape [1, 1, 2048, 64] holds 131072 elements, input holds 262144
  form:

- 2x  TypeError: _gen_reshape_strict() got an unexpected keyword argument 'pad_value'
  form:

- 2x  ValueError: gen_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":0}], shape=[32, 102
  form:

- 2x  ValueError: gen_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::WIDTH_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":0}], shape=[64, 128
  form:

- 1x  ValueError: gen_reshape: shape [1, 256] holds 256 elements, input holds 8192
  form:

- 1x  ValueError: gen_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":3}], shape=[128, 32
  form:

- 1x  ValueError: gen_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":0,"y":0}], shape=[64, 128
  form:

- 1x  ValueError: gen_reshape: memory_config MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":7}], shape=[128, 12
  form:

- 1x  ExcludedCell: gen_reshape: unsupported (refinement candidate): a sharded input whose reshape is not a view and whose native output shard placement is not derived (ROW_MAJOR, COL_MAJOR orientation, multi-range block
  form:

## Status after Refinement 7 (2026-12-03)

Every call of this list is answered by gen_reshape itself; the shim re-run over the same 565 test ids
(`ttnn_tests/run_with_shim.sh`) records **0 refusals of 633 calls** and 0 spec differences. The recorded forms (the
r19 list above holds only the reasons) are in `tests/ttnn/unit_tests/operations/gen_reshape/ttnn_unit_test_call_forms.json`
(164 distinct forms, 276 calls), replayed against native by `test_gen_reshape_ttnn_calls.py`. How each reason is served:

| r19 reason | Calls | Now |
|---|---|---|
| `TypeError:` (empty) | 118 | host tensors: reshaped on host (no device program, as native) |
| `sub_core_grids` keyword | 82 | taken: views ignore it, copies run on those cores only |
| `reshape_tile_mode` keyword | 12 | taken (native's program-selection hint; no meaning here) |
| output / input rank 5, 6 | 14 | any rank (outer dims fold into B) |
| zero entries `[0, 1]`, `[1, 0]`, `[0, 0, 5]`, `[0, 5, 0]` | 24 | zero-volume results, no program |
| dtype UINT16 | 3 | in SUPPORTED |
| DRAM width-sharded input (`padded_shape` relabel) | 3 | relabel: one page-copy program in the input's placement |
| `shape [..] holds N elements, input holds M` (`ttnn.Shape` shrink) | 7 | shrink: one page-copy program; `[32,256]->[1,256]` raises native's RuntimeError |
| `pad_value` keyword | 2 | tile padding filled with it (kPadFill) |
| `memory_config` sharded output (block / width, TILE and ROW_MAJOR) | 7 | the copy writes that placement |
| ExcludedCell: height-sharded ROW_MAJOR copy | 1 | rm_page_runs, native's derived shard placement |
| `input holds N pages, geometry expects M` (input is a view on a larger buffer) | 3 | page check `>=` |
