# g6_empty changelog

## Phase 0 (ttnn-implementer)
- Op file `g6_empty.py`: INPUT_TAGGERS (dtype, layout, out_scheme), SUPPORTED
  {bf16, TILE, interleaved}, EXCLUSIONS [], validate() with ValueError checks
  (shape / device / memory_config / shard coverage) before the support check.
- Body: one `ttnn.allocate_tensor_on_device(Shape, dtype, layout, device, memory_config)`,
  replicated over the mesh. No program descriptor, no kernels, no CBs — per
  op_design.md (zero work units) and spec rules 1/6, which forbid launching any
  device program. The acceptance test asserts zero new program-cache entries.
- Width-sharded (c3) is refused by UnsupportedAxisValue; it is a SUPPORTED-list
  knob-turn (refinement 1), the same allocation call.
