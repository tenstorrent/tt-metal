Every MiniMax-H3 request rebuilds the denoise preamble's RoPE tables and index tensors on the host and uploads them again, although they depend only on the request's shape. A server that gets the same shape over and over pays that cost on every request. This PR keeps those tensors on the devices and lets a request of the same shape reuse them.

### What changes

- `_BucketState` records the shape its tensors were last written for (`shape_key`). When the next request on that rung has the same key, `_denoise` skips the host build and the upload of the RoPE cos/sin tables, the AdaLN indices, the tile-row map pair, the timestep-slot indices and the assembly indices. The three shared index tensors (logical length, video and audio output indices) are reused the same way.
- The key is the packed layout's digest (new `MiniMaxH3PackedSequence.digest()`, a sha256 over every field), the rung, the VSA grid, the conditioning spec, the caps, the video and audio targets and the mixed-tile limit. It hits only when canvas, frame count and prompt token count all repeat; any other request rebuilds exactly as before.
- `StateTensor.keeps_value` says whether a buffer can still be trusted. A trace replay may overwrite any buffer allocated after that trace's capture, so a tensor is reused only if it was bound while no trace was live (`Tracer._traces_live` all zero); otherwise it is rewritten as before.

No flag: the reuse is on by default, and the output does not change.

### Merge with main

Head `a428516beb69` merges main at `6e05edfdd307`. Main was merged twice.

The first merge, `80b3cbcb1f3e`, took main at `4212b8a95a88`. Main had added the VSA path for Fast H3 (#66767) and the residency manager (#66950). One file conflicted, `pipeline_minimax_h3.py`, in four places. The resolution keeps main's structure and puts the reuse back around it:

- `_BucketState` keeps both sides' fields: this PR's shape key and tile-row flag, and main's VSA pre-pass.
- The VSA pre-pass still updates on every request, as on main. It is not part of the reuse.
- The shape key gains the VSA grid. With VSA on, the cached tensors follow the VSA tile order, which depends only on the layout, the grid, the SP factor and the rung (`build_vsa_geometry`). The layout digest and the rung were already in the key.
- The AdaLN indices use main's VSA-permuted `row_adaln` instead of recomputing it, and the RoPE, assembly and output index builders take main's `vsa_geometry` argument.

The second merge, `a428516beb69`, took main at `6e05edfdd307`, 145 commits later, with no conflict. In the files this PR changes or cites below, main changed three places, none of them in the reuse: the vision tower's load spec gained `create_cache: False` (`pipeline_minimax_h3.py:1918`), the VSA attention's program config gained `min_blocked_pack_tiles=2` (`attention_minimax_h3.py:553`), and `_force_copy_compile` now copies into a scratch tensor that it frees at once (`tracing.py:467-469`).

The reuse is still correct on this main (line numbers at this head):

- Residency manager. It cannot release or rebind a `StateTensor`: it holds none. `Residency.load` evicts only registered modules, by `deallocate_weights()` or `shard()` (`residency.py:22-23`, `:33-34`, `:80-94`), then runs their `on_evict` callbacks, by default `release_traces` (`residency.py:77`), which calls `Tracer.release_all()` (`pipeline_api.py:41-47`). The cached tensors are created once in `__init__` (`pipeline_minimax_h3.py:791-809`) and written only by `StateTensor.update` in `_denoise`. Releasing a trace frees the trace, not these buffers, and a later capture cannot allocate over a buffer that is still bound. Main still keeps the `Tracer._traces_live` count (`tracing.py:162-163`, `:300`, `:364`), so `keeps_value` (`tracing.py:48-54`, `:79`) still rejects a buffer bound while a trace was live.
- VSA path. Every input of the cached tensors is in the key, as above. The new VSA code frees only its own routing mask, gate and coarse output (`attention_minimax_h3.py:689`, `:772-773`, `block_topk_routing.py:363`), none of the tensors the reuse keeps.

### Tests

On this head, `a428516beb69`:

- The 3 new tests in `models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py`, CPU, no device, by exact id, on the development host: 3 passed. They ran with this head's Python against a ttnn library built from the `ltx-rt` branch, since no build of this commit was at hand on that host, with `--noconftest` and with one import that library lacks (`CompiledProgram`) stubbed.
- CI, [(Tier 1) Models Unit Tests run 46607724301](https://github.com/tenstorrent/tt-metal/actions/runs/46607724301), dispatched on this branch with `model=minimax-h3`: passed, with 9 jobs passed, 8 skipped and 0 failed. It built this commit (`Build Release ubuntu 22.04`) and ran `TT-DiT MiniMax-H3 component unit tests [bh_sc1]` and `Minimax H3 Memory Test [wh_llmbox]`. The memory test builds the pipeline and runs its full init warm-up on a mock 4x8 mesh, where device reads and writes are no-ops. The 8 skipped jobs are docker image, wheel and artifact-download steps.
- CI on the pull request: `Run Pre-commit Hooks`, the 10 other static checks that ran and the Cycode scans passed. The PR gate, merge gate and LLK perf regression gate workflows had every job skipped on this head; the PR gate does not run while a PR is a draft.
- Not run on this head: the Tier 1 `dit-common` job, the CI job that runs `models/tt_dit/tests/unit/`, this PR's new test file included. Its last run on this branch, [46053057874](https://github.com/tenstorrent/tt-metal/actions/runs/46053057874) on `80b3cbcb1f3e`, failed the same way as main's scheduled run of that day, [46060941920](https://github.com/tenstorrent/tt-metal/actions/runs/46060941920).

On the earlier head `80b3cbcb1f3e`, before the second merge of main, CPU, no device, by exact id:

```
python -m pytest \
  models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py \
  models/tt_dit/tests/models/minimax_h3/test_packing_minimax_h3.py \
  models/tt_dit/tests/unit/test_residency.py \
  models/tt_dit/tests/unit/test_tracer_registry.py \
  models/tt_dit/tests/models/minimax_h3/test_vsa_geometry_minimax_h3.py
```

82 passed, 5 skipped at that head:

- `test_minimax_h3_shape_cache.py` (this PR), 3 passed: the digest separates shapes, `keeps_value` is true only for a buffer bound before any trace, and a rung holds only its own shape.
- `test_packing_minimax_h3.py`, 39 passed, 5 skipped for the missing diffusers branch.
- Main's tests for the code the merge touches: `test_residency.py` 8 passed, `test_tracer_registry.py` 3 passed, `test_vsa_geometry_minimax_h3.py` 29 passed.

`pre-commit run --files` on the four files this PR changes passed at that head.

These ran with this branch's Python against a ttnn build of the ltx-rt branch, since no build of that main commit was at hand.

### Evidence

Measured on FastH3's `ltx-rt` branch, not on main, on a Blackhole Galaxy (4x8), with the same 12 requests before and after the change:

- Output is bit-identical: the video and audio sha256 match on all 12 requests.
- On requests that reuse everything, the preamble drops from 0.298 s (0.20 to 0.39) to 0.129 s (0.12 to 0.14). Step time is unchanged.
- A request whose canvas, frame count or prompt token count differs from the last one on its rung gains nothing.

That measurement ran with the denoise traced and without VSA. Main's 4x8 default runs the denoise untraced, so the gain there is not measured. Nothing in this PR ran on a device on main, and no speed was measured at this head.

The port differs from the `ltx-rt` change in three places:

- `ltx-rt` asks its tracer registry whether a trace is live. Main's registry (`Tracer.release_all`) has no such query, so this PR reads main's own `Tracer._traces_live` count instead.
- `ltx-rt` drops the shape keys on a weight load. This PR leaves that out: on main the reused tensors belong to the pipeline, a DiT eviction frees only weights and nothing releases a `StateTensor`, so they are still correct after a reload. The drop would only switch the reuse off wherever the DiT is evicted per request.
- Main has the VSA path, which `ltx-rt` did not have when the change was made, so the shape key here also holds the VSA grid.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

[Authored by AI]
