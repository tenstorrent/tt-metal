# Port Report — ccl/all_broadcast

**Outcome: PORTED**, together with `ccl/broadcast` in the same change. This op runs `ccl/broadcast`'s four
kernels and nothing else, so the two were ported as one unit and share one report:
`ccl/broadcast/METAL2_PORT_REPORT.md` (outcome table, provenance, TTNN factory, handoffs, successes, friction,
open items). The port plan for this op's factory is `METAL2_PORT_PLAN.md` in this directory.

What is specific to this op:
- `AllBroadcastProgramFactory::create_mesh_workload_artifacts` binds `output_tensors[ring_index]` per
  coordinate as `dst`, referencing the element of `tensor_return_value` (no copy).
- The two `GlobalSemaphore`s keep `sem_buffer_type` (`L1_SMALL` when `use_l1_small_for_semaphores`).
- Tests: `test_new_all_broadcast.py` 1×8 34 passed / 6 skipped, 2×4 5 passed / 1 skipped, 1×4 rejection
  2 passed; `tests/nightly/tg/ccl/test_all_broadcast.py` 8×4 5 passed / 1 skipped. The L1_SMALL test hangs
  on this Galaxy before and after the port (see the shared report).
- Dropped legacy plumbing specific to this op: the writer's placeholder `->address()` RTA 0 and the `RTArgList`
  rebuild that swapped in the `Buffer*`.
