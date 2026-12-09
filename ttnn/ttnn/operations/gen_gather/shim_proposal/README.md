# Refinement 5b: proposed shim change (to be applied by a human)

The ttnn-tests shim lives outside this checkout (`/localdev/pmilojevic/rec13/shim13/g6_shim.py`), so the agent
could not edit it in place. This folder holds a copy of the shim with the change applied and the one-hunk patch:

- `g6_shim_gather_force_native.patch`: adds `gather_force_native -> ttnn.gather` (that is, gen_gather under the shim)
  to the `G6_SHIM_FORCE=1` rebinding list, next to `reshape_force_native` / `pad_force_native`.
  `gather_force_codegen` stays native: it is the comparison leg, and `test_forced_codegen_refuses_out_of_scope_case`
  pins its native refusal text.
- `g6_shim.py`, `g6_ttnn_tests_plugin.py`, `sitecustomize.py`: the patched shim, reformatted by the repo's black hook (the other two files are otherwise unchanged
  copies), so the run below works from this folder.

Apply: `patch /localdev/pmilojevic/rec13/shim13/g6_shim.py < g6_shim_gather_force_native.patch`

Verified run (from /localdev/pmilojevic/rec13/pin, this folder on PYTHONPATH in place of shim13, plus
`G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_FORCE=1 G6_SHIM_OPS=gather`):
- `test_gather_codegen_routing.py`: all pass, including the 5 `test_gather_codegen_routing` cases. The warm-up
  through `gather_force_native` now caches gen_gather's program, so the routed `ttnn.gather` is a cache hit.
- `test_gather_invalid_indices.py::test_gather_invalid_indices_public_reproduction`: still fails. It greps the graph
  capture for the native `GatherCodegenProgramFactoryInterleaved` node. Only a native op can satisfy that, so it needs
  a gate exemption.
- `test_gather.py` (which also uses `gather_force_native` as its golden) and `test_universal_input_tm_gather.py`:
  241 passed, 19 failed. The same 19 fail with the original shim (`test_gather_rejects_non_32x32_tile` x12,
  `test_gather_docstring_supported_*` "docstring-unreadable" ...). They also fail with stock `ttnn.gather` and no shim
  at all, so they are not gen_gather failures and the binding does not change them.
- Apply the `.patch` to the original shim: it was diffed against the unformatted original, so it does not apply to these formatted copies.
